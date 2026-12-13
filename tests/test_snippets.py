import pickle

import numpy as np
import pytest
import sparse
from ezmsg.util.messages.axisarray import AxisArray, CoordinateAxis

from ezmsg.event.peak import ThresholdCrossingTransformer
from ezmsg.event.snippets import ThresholdSnippetsTransformer
from ezmsg.event.util.simulate import generate_white_noise_with_events

FS = 30_000.0
N_CH = 8
THRESHOLD = 2.5


def _msg(data: np.ndarray, start: int, ch_ax: CoordinateAxis, time_first: bool) -> AxisArray:
    time_ax = AxisArray.TimeAxis(fs=FS, offset=start / FS)
    if time_first:
        return AxisArray(data, dims=["time", "ch"], axes={"time": time_ax, "ch": ch_ax})
    return AxisArray(data.T.copy(), dims=["ch", "time"], axes={"time": time_ax, "ch": ch_ax})


def _chunks(n: int, rng: np.random.Generator):
    """Random chunk bounds, including empty and single-sample chunks."""
    start = 0
    while start < n:
        stop = min(n, start + int(rng.choice([0, 1, 7, 37, 300, 911])))
        yield start, stop
        start = stop


@pytest.mark.parametrize("time_first", [True, False])
@pytest.mark.parametrize("align_on_peak", [False, True])
def test_chunked_snippets_match_whole_signal(time_first: bool, align_on_peak: bool):
    rng = np.random.default_rng(0)
    x = generate_white_noise_with_events(FS, 1.0, N_CH, (20, 80), 0.02, THRESHOLD)
    n = x.shape[0]
    ch_ax = CoordinateAxis(data=np.array([f"ch{i}" for i in range(N_CH)]), dims=["ch"])
    settings = dict(threshold=THRESHOLD, align_on_peak=align_on_peak)
    pre, post = 10, 38

    # Ground truth: detect on the whole signal at once, cut from the array directly.
    whole = ThresholdCrossingTransformer(**settings)(_msg(x, 0, ch_ax, True)).data
    keep = (whole.coords[0] >= pre) & (whole.coords[0] + post <= n - 200)  # clear of both ends
    exp_samp, exp_ch = whole.coords[0][keep], whole.coords[1][keep]
    exp_wf = np.stack([x[s - pre : s + post, c] for s, c in zip(exp_samp, exp_ch)])
    assert len(exp_samp) > 100

    proc = ThresholdSnippetsTransformer(**settings, pre_dur=pre / FS, post_dur=post / FS)
    plain = ThresholdCrossingTransformer(**settings)
    outs = []
    for a, b in _chunks(n, rng):
        msg = _msg(x[a:b], a, ch_ax, time_first)
        events, snippets = proc(msg)
        # The events are exactly what ThresholdCrossing would have published.
        ref = plain(msg)
        assert events.axes["time"].offset == ref.axes["time"].offset
        assert np.array_equal(events.data.coords, ref.data.coords)
        assert events.data.shape == ref.data.shape
        outs.append(snippets)

    snip = outs[-1]
    assert snip.dims == ["event", "time"]
    assert snip.stream_dim == "event"
    assert snip.data.dtype == np.float32
    assert snip.axes["time"].gain == 1 / FS
    assert snip.axes["time"].offset == pytest.approx(-pre / FS)
    assert snip.axes["ch"] is ch_ax
    assert snip.axes["event"].data.dtype.names == ("time", "ch")

    wf = np.concatenate([o.data for o in outs])
    rec = np.concatenate([o.axes["event"].data for o in outs])
    samp = np.rint(rec["time"] * FS).astype(int)
    inside = (samp >= pre) & (samp + post <= n - 200)
    order = np.lexsort((rec["ch"][inside], samp[inside]))
    exp_order = np.lexsort((exp_ch, exp_samp))
    assert np.array_equal(samp[inside][order], exp_samp[exp_order])
    assert np.array_equal(rec["ch"][inside][order], exp_ch[exp_order])
    np.testing.assert_allclose(wf[inside][order], exp_wf[exp_order].astype(np.float32))
    # Every snippet is crossing-aligned: sample `pre` is past threshold (unless aligned on peak, the peak).
    assert np.all(wf[:, pre] >= THRESHOLD)


def test_segment_break_drops_pending_snippets_and_survives_pickle():
    x = np.zeros((1000, 2))
    x[995, 0] = 5.0  # too close to the end for its post samples
    x[500, 1] = 5.0
    ch_ax = CoordinateAxis(data=np.array(["a", "b"]), dims=["ch"])
    proc = ThresholdSnippetsTransformer(threshold=1.0)
    events, snippets = proc(_msg(x, 0, ch_ax, True))
    assert isinstance(events.data, sparse.COO) and events.data.nnz == 2
    assert snippets.data.shape == (1, 48)
    assert snippets.axes["event"].data["ch"].tolist() == [1]

    # A new segment: the pending event at 995 belongs to the old one and is not released.
    nxt = _msg(np.zeros((100, 2)), 1000, ch_ax, True)
    _, snippets = proc(AxisArray(nxt.data, nxt.dims, axes=nxt.axes, segment=1))
    assert snippets.data.shape == (0, 48)

    # The transport pickles messages between processes.
    back = pickle.loads(pickle.dumps(snippets))
    assert back.axes["event"].data.dtype == snippets.axes["event"].data.dtype
