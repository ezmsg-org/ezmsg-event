import numpy as np
import pytest
import sparse
from conftest import FS, N_CH, make_rate_msg
from ezmsg.util.messages.axisarray import AxisArray, CoordinateAxis, LinearAxis

from ezmsg.event.poissonevents import (
    PoissonEventSettings,
    PoissonEventTransformer,
)


def make_rate_message(
    rates: np.ndarray,
    bin_duration: float = 0.02,
    time_offset: float = 0.0,
) -> AxisArray:
    """Create an AxisArray message with firing rates.

    Args:
        rates: Array of shape (n_bins, n_channels) with firing rates in Hz.
        bin_duration: Duration of each bin in seconds.
        time_offset: Time offset for the first bin.

    Returns:
        AxisArray with the rates and appropriate axes.
    """
    n_channels = rates.shape[1]
    fs = 1.0 / bin_duration  # Sampling frequency for bins
    return AxisArray(
        data=rates,
        dims=["time", "ch"],
        axes={
            "time": LinearAxis.create_time_axis(fs=fs, offset=time_offset),
            "ch": CoordinateAxis(data=np.arange(n_channels).astype(str), dims=["ch"]),
        },
    )


class TestPoissonEventTransformer:
    def test_basic_event_generation(self):
        """Test that events are generated at approximately the expected rate."""
        np.random.seed(42)

        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        # 100 Hz rate, 10 bins of 20ms = 200ms total
        # Expected events: 100 * 0.2 = 20 events per channel
        n_bins = 10
        n_channels = 4
        rate = 100.0
        bin_duration = 0.02

        rates = np.full((n_bins, n_channels), rate)
        msg = make_rate_message(rates, bin_duration=bin_duration)

        result = transformer(msg)

        assert isinstance(result.data, sparse.COO)
        total_events = result.data.nnz

        # With 4 channels at 100 Hz for 200ms, expect ~80 events total
        # Allow reasonable variance (Poisson process)
        expected_total = rate * bin_duration * n_bins * n_channels
        assert total_events > expected_total * 0.5
        assert total_events < expected_total * 1.5

    def test_output_shape_and_sampling_rate(self):
        """Test that output has correct shape and time axis gain."""
        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        n_bins = 5
        n_channels = 8
        bin_duration = 0.02

        rates = np.full((n_bins, n_channels), 50.0)
        msg = make_rate_message(rates, bin_duration=bin_duration)

        result = transformer(msg)

        # Expected samples: n_bins * bin_duration * output_fs
        expected_samples = int(n_bins * bin_duration * 30_000)
        assert result.data.shape == (expected_samples, n_channels)
        assert result.axes["time"].gain == pytest.approx(1 / 30_000)

    def test_low_rate_generates_events_over_time(self):
        """Test that low rates eventually generate events across multiple chunks."""
        np.random.seed(123)

        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        # 10 Hz rate with 20ms bins: expected 0.2 events per bin per channel
        # Over 50 bins (1 second), expect ~10 events per channel
        n_bins = 50
        n_channels = 2
        rate = 10.0
        bin_duration = 0.02

        rates = np.full((n_bins, n_channels), rate)
        msg = make_rate_message(rates, bin_duration=bin_duration)

        result = transformer(msg)

        # Should have some events despite low rate
        assert result.data.nnz > 0

        # Check approximately correct rate
        total_time = n_bins * bin_duration
        expected_events = rate * total_time * n_channels
        assert result.data.nnz > expected_events * 0.3
        assert result.data.nnz < expected_events * 2.0

    def test_state_persistence_across_chunks(self):
        """Test that state carries over correctly between processing calls."""
        np.random.seed(456)

        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        n_channels = 4
        rate = 50.0
        bin_duration = 0.02
        n_bins_per_chunk = 5

        total_events = 0
        for chunk_idx in range(10):
            rates = np.full((n_bins_per_chunk, n_channels), rate)
            time_offset = chunk_idx * n_bins_per_chunk * bin_duration
            msg = make_rate_message(rates, bin_duration=bin_duration, time_offset=time_offset)

            result = transformer(msg)
            total_events += result.data.nnz

        # Total time: 10 chunks * 5 bins * 20ms = 1 second
        # Expected: 50 Hz * 1s * 4 channels = 200 events
        expected_total = 200
        assert total_events > expected_total * 0.6
        assert total_events < expected_total * 1.5

    def test_rate_change_low_to_high(self):
        """Test the key scenario: low rate followed by high rate."""
        np.random.seed(789)

        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        n_channels = 10
        bin_duration = 0.02

        # First chunk: very low rate (should accumulate progress toward events)
        low_rates = np.full((5, n_channels), 1.0)  # 1 Hz
        msg1 = make_rate_message(low_rates, bin_duration=bin_duration, time_offset=0.0)
        result1 = transformer(msg1)

        # Second chunk: high rate (should trigger events quickly)
        high_rates = np.full((5, n_channels), 100.0)  # 100 Hz
        msg2 = make_rate_message(high_rates, bin_duration=bin_duration, time_offset=0.1)
        result2 = transformer(msg2)

        # The high-rate chunk should have many events
        # Expected for 100 Hz * 0.1s * 10 channels = 100 events
        assert result2.data.nnz > 50  # At least half expected

        # The low-rate chunk might have few or no events
        # 1 Hz * 0.1s * 10 channels = 1 event expected
        assert result1.data.nnz < 20  # Should be very few

    def test_rate_change_high_to_low(self):
        """Test high rate followed by low rate - accumulated state should persist."""
        np.random.seed(101)

        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        n_channels = 8
        bin_duration = 0.02

        # First chunk: high rate
        high_rates = np.full((5, n_channels), 100.0)
        msg1 = make_rate_message(high_rates, bin_duration=bin_duration, time_offset=0.0)
        result1 = transformer(msg1)

        # Store the state after high-rate processing
        _ = transformer.state.accumulated.copy()

        # Second chunk: very low rate
        low_rates = np.full((50, n_channels), 0.1)  # 0.1 Hz - very low
        msg2 = make_rate_message(low_rates, bin_duration=bin_duration, time_offset=0.1)
        result2 = transformer(msg2)

        # High-rate chunk should have many events
        assert result1.data.nnz > 20

        # Low-rate chunk: some channels might event due to accumulated progress
        # from the high-rate chunk, but overall should be sparse
        # 0.1 Hz * 1s * 8 channels = 0.8 events expected from rate alone
        # But accumulated state might cause a few more
        assert result2.data.nnz < 30

    def test_zero_rate_no_events(self):
        """Test that zero rate produces no events."""
        settings = PoissonEventSettings(output_fs=30_000, min_rate=1e-10)
        transformer = PoissonEventTransformer(settings)

        n_bins = 10
        n_channels = 4
        bin_duration = 0.02

        # Use min_rate (effectively zero)
        rates = np.full((n_bins, n_channels), 1e-10)
        msg = make_rate_message(rates, bin_duration=bin_duration)

        result = transformer(msg)

        # Should have no events (or extremely few due to numerical precision)
        assert result.data.nnz == 0

    def test_gcxs_layout(self):
        """Test that GCXS layout option works correctly."""
        np.random.seed(202)

        settings = PoissonEventSettings(
            output_fs=30_000,
            layout="gcxs",
            compress_dims=[0],
        )
        transformer = PoissonEventTransformer(settings)

        rates = np.full((5, 4), 50.0)
        msg = make_rate_message(rates, bin_duration=0.02)

        result = transformer(msg)

        assert isinstance(result.data, sparse.GCXS)

    def test_assume_counts_mode(self):
        """Test that assume_counts correctly interprets input as event counts."""
        np.random.seed(303)

        settings = PoissonEventSettings(output_fs=30_000, assume_counts=True)
        transformer = PoissonEventTransformer(settings)

        n_bins = 10
        n_channels = 4
        bin_duration = 0.02

        # Input as counts: 2 events per bin = 100 Hz rate
        counts = np.full((n_bins, n_channels), 2.0)
        msg = make_rate_message(counts, bin_duration=bin_duration)

        result = transformer(msg)

        # Expected rate = 2 / 0.02 = 100 Hz
        # Expected events = 100 * 0.2 * 4 = 80
        expected = 80
        assert result.data.nnz > expected * 0.5
        assert result.data.nnz < expected * 1.5

    def test_event_times_within_bounds(self):
        """Test that all event times fall within valid sample range."""
        np.random.seed(404)

        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        n_bins = 5
        n_channels = 8
        bin_duration = 0.02

        rates = np.full((n_bins, n_channels), 200.0)  # High rate
        msg = make_rate_message(rates, bin_duration=bin_duration)

        result = transformer(msg)

        total_samples = int(n_bins * bin_duration * 30_000)

        # All time coordinates should be within bounds
        if result.data.nnz > 0:
            time_coords = result.data.coords[0]
            assert np.all(time_coords >= 0)
            assert np.all(time_coords < total_samples)

            ch_coords = result.data.coords[1]
            assert np.all(ch_coords >= 0)
            assert np.all(ch_coords < n_channels)

    def test_channel_axis_position(self):
        """Test that channel axis in non-standard position is handled correctly."""
        np.random.seed(505)

        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        n_bins = 5
        n_channels = 4
        bin_duration = 0.02
        fs = 1.0 / bin_duration

        # Create message with channel axis first (transposed)
        rates = np.full((n_channels, n_bins), 50.0)
        msg = AxisArray(
            data=rates,
            dims=["ch", "time"],
            axes={
                "time": LinearAxis.create_time_axis(fs=fs, offset=0.0),
                "ch": CoordinateAxis(data=np.arange(n_channels).astype(str), dims=["ch"]),
            },
        )

        result = transformer(msg)

        expected_samples = int(n_bins * bin_duration * 30_000)
        assert result.data.shape == (expected_samples, n_channels)

    def test_statistical_properties(self):
        """Test that event intervals follow expected exponential distribution."""
        np.random.seed(606)

        settings = PoissonEventSettings(output_fs=30_000)
        transformer = PoissonEventTransformer(settings)

        # Long duration to get good statistics
        n_bins = 100
        n_channels = 1
        rate = 50.0
        bin_duration = 0.02

        rates = np.full((n_bins, n_channels), rate)
        msg = make_rate_message(rates, bin_duration=bin_duration)

        result = transformer(msg)

        # Extract event times for the single channel
        event_samples = result.data.coords[0]
        event_times = event_samples / settings.output_fs

        if len(event_times) > 10:
            # Calculate inter-event intervals
            sorted_times = np.sort(event_times)
            isis = np.diff(sorted_times)

            # Mean ISI should be approximately 1/rate
            expected_mean_isi = 1 / rate
            actual_mean_isi = np.mean(isis)

            # Allow 50% tolerance due to finite sample size
            assert actual_mean_isi > expected_mean_isi * 0.5
            assert actual_mean_isi < expected_mean_isi * 2.0

    def test_empty_time_after_init(self):
        """Normal → empty → normal: mid-stream empty message."""
        proc = PoissonEventTransformer(PoissonEventSettings(output_fs=FS))

        msg1 = make_rate_msg(5, offset=0.0)  # 5 bins at 50 Hz = 100ms
        msg_empty = make_rate_msg(0, offset=0.1)
        msg2 = make_rate_msg(5, offset=0.1)

        out1 = proc(msg1)
        assert isinstance(out1.data, sparse.SparseArray)

        out_empty = proc(msg_empty)
        assert isinstance(out_empty.data, sparse.SparseArray)

        out2 = proc(msg2)
        assert isinstance(out2.data, sparse.SparseArray)
        assert out2.data.shape[1] == N_CH

    def test_empty_time_first(self):
        """Empty → normal: empty first message triggers _reset_state on empty data."""
        proc = PoissonEventTransformer(PoissonEventSettings(output_fs=FS))

        msg_empty = make_rate_msg(0, offset=0.0)
        msg_normal = make_rate_msg(5, offset=0.0)

        out_empty = proc(msg_empty)
        assert isinstance(out_empty.data, sparse.SparseArray)

        out_normal = proc(msg_normal)
        assert isinstance(out_normal.data, sparse.SparseArray)
        assert out_normal.data.shape[1] == N_CH


@pytest.mark.parametrize("layout, array_type", [("coo", sparse.COO), ("gcxs", sparse.GCXS)])
def test_empty_output_has_the_configured_layout(layout, array_type):
    """#47: an empty message came out as COO even with layout="gcxs"."""
    proc = PoissonEventTransformer(PoissonEventSettings(output_fs=1000.0, layout=layout))
    full = proc(make_rate_msg(5))
    empty = proc(make_rate_msg(0, offset=0.1))
    assert type(full.data) is array_type
    assert type(empty.data) is array_type
    assert empty.data.shape == (0, N_CH)


def test_fractional_rate_ratio_raises():
    """#44: 30 Hz input to 1 kHz output is 33.3 samples per bin; events piled onto each chunk's last sample."""
    proc = PoissonEventTransformer(PoissonEventSettings(output_fs=1000.0))
    with pytest.raises(ValueError, match="whole multiple"):
        proc(make_rate_msg(10, bin_fs=30.0))


# 1000 / 21 Hz: its period times 1000 is 20.999999999999996, which int() truncated to 20.
@pytest.mark.parametrize("bin_fs, output_fs", [(50.0, 1000.0), (100.0, 30_000.0), (1000.0 / 21, 1000.0)])
def test_output_spans_the_input_without_pile_up(bin_fs, output_fs):
    """Each chunk covers exactly its input's duration, and its last sample collects no excess of events."""
    proc = PoissonEventTransformer(PoissonEventSettings(output_fs=output_fs))
    n_bins, rate = 10, 200.0
    last, total = 0, 0
    for i in range(200):
        out = proc(make_rate_msg(n_bins, rate_hz=rate, bin_fs=bin_fs, offset=i * n_bins / bin_fs))
        assert out.data.shape[0] == round(n_bins * output_fs / bin_fs)
        last += int((out.data.coords[0] == out.data.shape[0] - 1).sum())
        total += out.data.nnz
    # Expect about total / samples-per-chunk on the last sample; pile-up gave ~1% of all events.
    assert last < 5 * total / out.data.shape[0] + 5


def _seeded_events(seed, rates, chunk_bins):
    proc = PoissonEventTransformer(PoissonEventSettings(output_fs=30_000, seed=seed))
    outs = [proc(make_rate_message(rates[i : i + chunk_bins])).data for i in range(0, len(rates), chunk_bins)]
    return sparse.concatenate(outs, axis=0).todense()


def test_seed_is_reproducible_across_chunking_and_threads():
    import numba

    rates = np.random.default_rng(0).uniform(0, 300, size=(200, 16))
    ref = _seeded_events(7, rates, 200)
    assert ref.sum() > 0
    np.testing.assert_array_equal(_seeded_events(7, rates, 200), ref)
    np.testing.assert_array_equal(_seeded_events(7, rates, 13), ref)
    n_threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        np.testing.assert_array_equal(_seeded_events(7, rates, 50), ref)
    finally:
        numba.set_num_threads(n_threads)
    assert not np.array_equal(_seeded_events(8, rates, 200), ref)


def test_unseeded_runs_differ():
    rates = np.full((50, 8), 100.0)
    assert not np.array_equal(_seeded_events(None, rates, 50), _seeded_events(None, rates, 50))


def test_seeded_draws_are_exp1():
    from ezmsg.event.poissonevents import _exp1_all

    rng = np.random.SeedSequence(1).generate_state(1, np.uint64)
    draws = np.concatenate([_exp1_all(rng) for _ in range(20_000)])
    assert draws.min() >= 0
    assert abs(draws.mean() - 1) < 0.03 and abs(draws.var() - 1) < 0.06
