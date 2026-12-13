"""
Threshold crossings plus the waveform snippet around each one.

:class:`ThresholdSnippets` runs the same detection as :class:`~ezmsg.event.peak.ThresholdCrossing`
and publishes its events unchanged on ``OUTPUT_SIGNAL``, so it can replace that unit in a
pipeline. ``OUTPUT_WAVEFORMS`` adds the signal around each event, packed densely:

* ``data``: float32 ``(event, time)``, ``pre`` + ``post`` samples per event.
* ``axes["time"]``: offset ``-pre / fs``, so ``0`` is the event sample.
* ``axes["event"]``: a structured :class:`CoordinateAxis` with a ``time`` field (the event's
  time on the input clock) and one integer field per feature dim of the input (e.g. ``ch``).
* The input's feature axes (e.g. ``ch``, with labels and geometry) pass through unchanged.

A snippet is released once its ``post`` samples have arrived, so ``OUTPUT_WAVEFORMS`` lags
``OUTPUT_SIGNAL`` by that much. Events too close to a segment start for their ``pre`` samples,
or still waiting for their ``post`` samples at a segment break, get no snippet; their events
are still published.
"""

import typing

import ezmsg.core as ez
import numpy as np
import sparse
from ezmsg.baseproc import BaseProcessorUnit, BaseStatefulTransformer, processor_state
from ezmsg.sigproc.util.segment import ConfigChain
from ezmsg.util.messages.axisarray import AxisArray, CoordinateAxis, LinearAxis

from ezmsg.event.peak import ThresholdCrossingTransformer, ThresholdSettings


class ThresholdSnippetsSettings(ThresholdSettings):
    pre_dur: float = 10 / 30_000
    """Signal kept before each event sample, in seconds (10 samples at 30 kHz, as Central)."""

    post_dur: float = 38 / 30_000
    """Signal kept from the event sample on, in seconds (38 samples at 30 kHz: 48 in all)."""


@processor_state
class ThresholdSnippetsState:
    detector: ThresholdCrossingTransformer | None = None

    pre: int = 0
    post: int = 0

    buffer: np.ndarray | None = None
    """Recent input, stream dimension first."""

    buffer_start: int = 0
    """Sample index of ``buffer[0]``, counted from the segment's first sample."""

    pending_samp: np.ndarray | None = None
    """Sample index of each event still waiting for its ``post`` samples."""

    pending_feat: tuple[np.ndarray, ...] = ()
    """Feature indices of those events, one array per feature dim."""

    pending_time: np.ndarray | None = None

    configs: ConfigChain | None = None


class ThresholdSnippetsTransformer(
    BaseStatefulTransformer[ThresholdSnippetsSettings, AxisArray, tuple[AxisArray, AxisArray], ThresholdSnippetsState]
):
    """Returns ``(events, snippets)``; see the module docstring for the snippet layout."""

    def _reset_state(self, message: AxisArray) -> None:
        # The detector takes these settings as its own: they are a ThresholdSettings.
        self._state.detector = ThresholdCrossingTransformer(settings=self.settings)
        self._reset_segment(message)

    def _reset_segment(self, message: AxisArray) -> None:
        # The detector sees the same message and handles its own segment reset.
        self._state.buffer = None
        self._state.buffer_start = 0
        self._state.pending_samp = None
        self._state.pending_feat = ()
        self._state.pending_time = None

    def _process(self, message: AxisArray) -> tuple[AxisArray, AxisArray]:
        state = self._state
        events = state.detector(message)
        axis = state.detector.state.axis
        time_axis = message.axes[axis]
        gain = time_axis.gain

        if state.buffer is None:
            # The first message of a segment; the detector has just resolved its axis.
            state.pre = int(round(self.settings.pre_dur / gain))
            state.post = int(round(self.settings.post_dur / gain))
            state.configs = ConfigChain("snippets", state.pre, state.post)

        # The detector's output is stream-dim first, whatever the input's layout.
        signal = np.moveaxis(np.asarray(message.data), message.get_axis_idx(axis), 0)
        start = 0 if state.buffer is None else state.buffer_start + state.buffer.shape[0]
        state.buffer = signal if state.buffer is None else np.concatenate((state.buffer, signal), axis=0)

        # Events may start before this message (the detector holds samples back); place them.
        ev_axis = events.axes[axis]
        ev_start = start + int(round((ev_axis.offset - time_axis.offset) / gain))
        if isinstance(events.data, sparse.COO):
            coords = tuple(events.data.coords)
        else:
            coords = np.nonzero(np.asarray(events.data))
        rows = np.asarray(coords[0], dtype=np.int64)
        samp = ev_start + rows
        times = ev_axis.offset + rows * gain
        feat = tuple(np.asarray(c, dtype=np.int64) for c in coords[1:])
        if state.pending_samp is not None:
            samp = np.concatenate((state.pending_samp, samp))
            times = np.concatenate((state.pending_time, times))
            feat = tuple(np.concatenate((p, f)) for p, f in zip(state.pending_feat, feat))

        n_seen = state.buffer_start + state.buffer.shape[0]
        ready = samp + state.post <= n_seen
        usable = ready & (samp - state.pre >= state.buffer_start)
        offsets = np.arange(-state.pre, state.post)
        idx = (samp[usable] - state.buffer_start)[:, None] + offsets[None, :]
        wf = state.buffer[(idx,) + tuple(f[usable, None] for f in feat)].astype(np.float32)

        state.pending_samp = samp[~ready]
        state.pending_time = times[~ready]
        state.pending_feat = tuple(f[~ready] for f in feat)

        # Keep what a pending event, or an event the detector has yet to emit, could need.
        held = state.detector.state.data.shape[0]
        keep_from = n_seen - held - state.pre
        if state.pending_samp.size:
            keep_from = min(keep_from, int(state.pending_samp.min()) - state.pre)
        drop = max(keep_from - state.buffer_start, 0)
        if drop:
            state.buffer = state.buffer[drop:]
            state.buffer_start += drop

        feat_dims = list(events.dims[1:])
        rec = np.empty(wf.shape[0], dtype=[("time", np.float64)] + [(d, np.int32) for d in feat_dims])
        rec["time"] = times[usable]
        for d, f in zip(feat_dims, feat):
            rec[d] = f[usable]
        snippets = AxisArray(
            data=wf,
            dims=["event", "time"],
            axes={
                **{d: message.axes[d] for d in feat_dims if d in message.axes},
                "event": CoordinateAxis(data=rec, dims=["event"], unit="s"),
                "time": LinearAxis(gain=gain, offset=-state.pre * gain, unit="s"),
            },
            key=message.key,
            stream_dim="event",
            segment=message.segment,
            config_id=state.configs.update(message.config_id),
        )
        return events, snippets


class ThresholdSnippets(BaseProcessorUnit[ThresholdSnippetsSettings]):
    """:class:`~ezmsg.event.peak.ThresholdCrossing` that also publishes waveform snippets."""

    SETTINGS = ThresholdSnippetsSettings

    INPUT_SIGNAL = ez.InputStream(AxisArray)
    OUTPUT_SIGNAL = ez.OutputStream(AxisArray)
    OUTPUT_WAVEFORMS = ez.OutputStream(AxisArray)

    def create_processor(self) -> None:
        self.processor = ThresholdSnippetsTransformer(settings=self.SETTINGS)

    @ez.subscriber(INPUT_SIGNAL)
    @ez.publisher(OUTPUT_SIGNAL)
    @ez.publisher(OUTPUT_WAVEFORMS)
    async def on_signal(self, message: AxisArray) -> typing.AsyncGenerator:
        events, snippets = await self.processor.__acall__(message)
        yield self.OUTPUT_SIGNAL, events
        if snippets.data.shape[0]:
            yield self.OUTPUT_WAVEFORMS, snippets
