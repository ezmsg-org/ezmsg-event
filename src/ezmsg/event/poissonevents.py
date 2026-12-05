import ezmsg.core as ez
import numba
import numpy as np
import numpy.typing as npt
import sparse
from ezmsg.baseproc import (
    BaseStatefulTransformer,
    BaseTransformerUnit,
    processor_state,
    resolve_stream_dim,
)
from ezmsg.sigproc.util.segment import ConfigChain
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

_WEYL = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)


@numba.jit(nopython=True, cache=True)
def _exp1(rng: np.uint64) -> tuple[float, np.uint64]:
    """One Exp(1) draw from a SplitMix64 stream; returns the draw and the advanced stream state.

    Each channel owns its stream, so its draws don't depend on numba's threads or on chunking."""
    rng = rng + _WEYL
    z = (rng ^ (rng >> np.uint64(30))) * _MIX1
    z = (z ^ (z >> np.uint64(27))) * _MIX2
    z = z ^ (z >> np.uint64(31))
    return -np.log(1.0 - (z >> np.uint64(11)) * (1.0 / 9007199254740992.0)), rng


@numba.jit(nopython=True, cache=True)
def _exp1_all(rng: np.ndarray) -> np.ndarray:
    """One Exp(1) draw per channel; advances ``rng`` in place."""
    out = np.empty(len(rng))
    for ch in range(len(rng)):
        out[ch], rng[ch] = _exp1(rng[ch])
    return out


@numba.jit(nopython=True, cache=True)
def _inhomogeneous_poisson_generator(
    rates: np.ndarray,  # (n_bins,) rates for this channel
    accumulated: float,  # initial accumulated value
    threshold: float,  # initial threshold
    rng: np.uint64,  # this channel's random stream state
    bin_duration: float,
    output_fs: float,
    samples_per_bin: int,
    max_events: int,
) -> tuple[np.ndarray, int, float, float, np.uint64]:
    """
    Inhomogeneous Poisson process event generator using the integration method.

    Returns:
        event_samples: pre-allocated array of event sample indices
        n_events: actual number of events generated
        accumulated: updated accumulated value for next chunk
        threshold: updated threshold for next chunk
        rng: updated random stream state for next chunk
    """
    event_samples = np.empty(max_events, dtype=np.int64)
    n_events = 0
    n_bins = len(rates)

    for t in range(n_bins):
        rate = rates[t]
        time_in_bin = 0.0

        while True:
            time_to_event = (threshold - accumulated) / rate
            event_time = time_in_bin + time_to_event

            if event_time >= bin_duration:
                # No more events in this bin
                accumulated += rate * (bin_duration - time_in_bin)
                break

            # Record event
            if n_events < max_events:
                # Offset by whole bins after flooring, so the sample doesn't depend on where chunks split.
                event_sample = int(event_time * output_fs) + t * samples_per_bin
                event_samples[n_events] = event_sample
                n_events += 1

            # Update state for next event
            time_in_bin = event_time
            accumulated = 0.0
            threshold, rng = _exp1(rng)

    return event_samples, n_events, accumulated, threshold, rng


@numba.jit(nopython=True, parallel=True, cache=True)
def _generate_events_all_channels(
    rates_array: np.ndarray,  # (n_bins, n_channels)
    accumulated: np.ndarray,  # (n_channels,)
    threshold: np.ndarray,  # (n_channels,)
    rng: np.ndarray,  # (n_channels,) uint64 random stream states
    bin_duration: float,
    output_fs: float,
    samples_per_bin: int,
    max_events_per_channel: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate events for all channels in parallel.

    Returns:
        all_event_samples: (n_channels, max_events_per_channel) event sample indices
        event_counts: (n_channels,) number of events per channel
        accumulated_out: (n_channels,) updated accumulated values
        threshold_out: (n_channels,) updated thresholds
        rng_out: (n_channels,) updated random stream states
    """
    n_bins, n_channels = rates_array.shape

    # Pre-allocate output arrays
    all_event_samples = np.empty((n_channels, max_events_per_channel), dtype=np.int64)
    event_counts = np.empty(n_channels, dtype=np.int64)
    accumulated_out = np.empty(n_channels, dtype=np.float64)
    threshold_out = np.empty(n_channels, dtype=np.float64)
    rng_out = np.empty(n_channels, dtype=np.uint64)

    # Process each channel in parallel
    for ch in numba.prange(n_channels):
        rates = rates_array[:, ch]
        samples, count, acc, thresh, rng_out[ch] = _inhomogeneous_poisson_generator(
            rates,
            accumulated[ch],
            threshold[ch],
            rng[ch],
            bin_duration,
            output_fs,
            samples_per_bin,
            max_events_per_channel,
        )
        all_event_samples[ch, :] = samples
        event_counts[ch] = count
        accumulated_out[ch] = acc
        threshold_out[ch] = thresh

    return all_event_samples, event_counts, accumulated_out, threshold_out, rng_out


@numba.jit(nopython=True, cache=True)
def _flatten_events_unsorted(
    all_event_samples: np.ndarray,  # (n_channels, max_events)
    event_counts: np.ndarray,  # (n_channels,)
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten per-channel event arrays into coordinate arrays (unsorted)."""
    total_events = np.sum(event_counts)

    if total_events == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    event_samples = np.empty(total_events, dtype=np.int64)
    event_channels = np.empty(total_events, dtype=np.int64)

    idx = 0
    for ch in range(len(event_counts)):
        count = event_counts[ch]
        if count > 0:
            for i in range(count):
                event_samples[idx + i] = all_event_samples[ch, i]
                event_channels[idx + i] = ch
            idx += count

    return event_samples, event_channels


class PoissonEventSettings(ez.Settings):
    output_fs: float = 30_000
    """Output sampling rate. Must be a whole multiple of the input's rate, so each input bin spans a
    whole number of output samples.

    Output values are event counts per output sample: usually 1, but at high rates two events of a
    Poisson process can fall in one sample (about ``rate / output_fs`` of them)."""

    layout: str = "coo"
    """Layout of the output event train sparse array. Options are 'coo' or 'gcxs'"""

    compress_dims: list[int] | None = None
    """Dimensions to compress. Ignored if layout is 'coo'."""

    assume_counts: bool = False
    """If True, input is event counts per bin. If False, input is firing rate in Hz."""

    min_rate: float = 1e-6
    """Minimum rate to avoid division by zero."""

    max_rate: float = 500.0
    """Maximum expected firing rate (Hz). Used to pre-allocate event arrays."""

    seed: int | None = None
    """Seed for the spike times. The same seed and input rates give the same events, however the input
    is chunked and however many threads numba uses. None draws a fresh seed from the OS on each reset."""


@processor_state
class PoissonEventState:
    accumulated: npt.NDArray | None = None
    """Integrated rate since last event for each channel."""

    threshold: npt.NDArray | None = None
    """Exp(1) threshold for next event for each channel."""

    rng: npt.NDArray | None = None
    """Random stream state (uint64) for each channel, seeded from ``settings.seed``."""

    configs: ConfigChain | None = None
    """Derives the output's config_id (sparse int8 events at ``output_fs``) from the input's."""

    dims: list[str] | None = None
    """Output dims: the resolved stream dimension, then the channel dimension (input must be 2-D)."""

    samples_per_bin: int = 0
    """Output samples per input bin: ``output_fs`` times the input's sample period, a whole number."""


class PoissonEventTransformer(BaseStatefulTransformer[PoissonEventSettings, AxisArray, AxisArray, PoissonEventState]):
    def _reset_state(self, message: AxisArray) -> None:
        if message.data.ndim != 2:
            raise ValueError(f"PoissonEvent needs 2-D (time, ch) rates, got dims {message.dims}.")
        axis = resolve_stream_dim(message, self.STREAMING_DIMS)
        self.state.dims = [axis] + [d for d in message.dims if d != axis]
        n_channels = message.data.shape[message.get_axis_idx(self.state.dims[1])]
        self.state.accumulated = np.zeros(n_channels)
        self.state.rng = np.random.SeedSequence(self.settings.seed).generate_state(n_channels, np.uint64)
        self.state.threshold = _exp1_all(self.state.rng)
        compress = None if self.settings.layout == "coo" else self.settings.compress_dims
        self.state.configs = ConfigChain(self.settings.output_fs, self.settings.layout, compress)
        samples_per_bin = message.axes[axis].gain * self.settings.output_fs
        if round(samples_per_bin) < 1 or abs(samples_per_bin - round(samples_per_bin)) > 1e-6:
            # A fractional ratio truncated the output short of the input's duration: events past the end
            # piled onto each chunk's last sample, and the output timeline drifted from the input's.
            raise ValueError(
                f"PoissonEvent output_fs ({self.settings.output_fs:g} Hz) must be a whole multiple of the "
                f"input rate ({1 / message.axes[axis].gain:g} Hz); it gives {samples_per_bin:g} output "
                "samples per input sample."
            )
        self.state.samples_per_bin = round(samples_per_bin)

    def _as_layout(self, event_array: sparse.COO) -> sparse.SparseArray:
        """Convert to the configured layout, so empty and non-empty outputs share one array type."""
        if self.settings.layout == "gcxs":
            return sparse.GCXS.from_coo(event_array, compressed_axes=self.settings.compress_dims)
        return event_array

    def _process(self, message: AxisArray) -> AxisArray:
        axis, ch_dim = self.state.dims
        time_ax = message.get_axis_idx(axis)
        n_bins = message.data.shape[time_ax]
        bin_duration = message.axes[axis].gain
        total_samples = n_bins * self.state.samples_per_bin

        if n_bins == 0:
            ch_ax = message.get_axis_idx(ch_dim)
            n_channels = message.data.shape[ch_ax]
            event_array = self._as_layout(
                sparse.COO(
                    coords=np.zeros((2, 0), dtype=np.int64),
                    data=np.zeros(0, dtype=np.int8),
                    shape=(0, n_channels),
                )
            )
            return replace(
                message,
                data=event_array,
                dims=[axis, ch_dim],
                axes={
                    **message.axes,
                    axis: replace(message.axes[axis], gain=1 / self.settings.output_fs),
                },
                config_id=self.state.configs.update(message.config_id),
            )

        # Get rates array with shape (n_bins, n_channels), contiguous for numba
        rates_array = message.data / bin_duration if self.settings.assume_counts else message.data
        if time_ax != 0:
            rates_array = np.moveaxis(rates_array, time_ax, 0)
        rates_array = np.ascontiguousarray(np.maximum(rates_array, self.settings.min_rate))
        n_channels = rates_array.shape[1]

        # Estimate max events per channel based on actual input rates
        total_time = n_bins * bin_duration
        max_input_rate = np.max(rates_array)
        max_events_per_channel = max(int(max_input_rate * total_time * 3) + 10, 20)

        # Generate events using numba (parallel across channels)
        all_event_samples, event_counts, accumulated_out, threshold_out, rng_out = _generate_events_all_channels(
            rates_array,
            self.state.accumulated,
            self.state.threshold,
            self.state.rng,
            bin_duration,
            self.settings.output_fs,
            self.state.samples_per_bin,
            max_events_per_channel,
        )

        # Update state for next chunk
        self.state.accumulated = accumulated_out
        self.state.threshold = threshold_out
        self.state.rng = rng_out

        # Flatten per-channel arrays into coordinate arrays
        event_samples, event_channels = _flatten_events_unsorted(all_event_samples, event_counts)

        # Build sparse array (COO handles sorting internally)
        if len(event_samples) > 0:
            # Only float rounding at the last bin's end can reach total_samples.
            event_samples = np.clip(event_samples, 0, total_samples - 1)
            event_coords = np.vstack([event_samples, event_channels])
            event_data = np.ones(len(event_samples), dtype=np.int8)
        else:
            event_coords = np.zeros((2, 0), dtype=np.int64)
            event_data = np.zeros(0, dtype=np.int8)

        event_array = self._as_layout(
            sparse.COO(
                coords=event_coords,
                data=event_data,
                shape=(total_samples, n_channels),
            )
        )

        return replace(
            message,
            data=event_array,
            dims=[axis, ch_dim],
            axes={
                **message.axes,
                axis: replace(message.axes[axis], gain=1 / self.settings.output_fs),
            },
            config_id=self.state.configs.update(message.config_id),
        )


class PoissonEventUnit(BaseTransformerUnit[PoissonEventSettings, AxisArray, AxisArray, PoissonEventTransformer]):
    SETTINGS = PoissonEventSettings
