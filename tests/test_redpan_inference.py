"""Smoke tests for `rose.redpan_inference`.

Targets the helpers that need no TensorFlow model, so the suite stays fast,
and the input checks of the RED-PAN-60s wrapper in `rose.pickers`. The full
REDPAN.predict path is tested in test_redpan_predict.py when TensorFlow is
installed. Among other things these tests check that the noise padding does
not depend on the global NumPy random state.
"""
from __future__ import annotations

import warnings

import numpy as np

from rose.redpan_inference.picks import pred_postprocess
from rose.redpan_inference.utils import (
    find_reference_signal,
    generate_matching_noise,
    stream_standardize,
)


def test_find_reference_signal_skips_a_flat_start():
    """`find_reference_signal` returns the first window that is not flat, so a
    start filled with zeros (a gap) is not used as the noise reference."""
    x = np.random.default_rng(0).normal(0, 1, 10000).astype(np.float32)
    x[:1000] = 0.0
    ref = find_reference_signal(x, window_size=500, max_search=5000)
    assert ref.shape == (500,)
    assert np.count_nonzero(ref) > 300


def test_generate_matching_noise_with_seed_is_deterministic():
    """Two calls with the same seeded Generator produce identical noise, and
    seeding the global np.random state does not change it."""
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    ref = np.random.default_rng(0).normal(0, 1, 1000).astype(np.float32)
    noise_a = generate_matching_noise(ref, 6000, rng=rng_a)
    noise_b = generate_matching_noise(ref, 6000, rng=rng_b)
    assert np.allclose(noise_a, noise_b)

    # And: seeding the global doesn't affect us.
    np.random.seed(123)
    noise_c = generate_matching_noise(ref, 6000, rng=np.random.default_rng(42))
    assert np.allclose(noise_a, noise_c)


def test_generate_matching_noise_short_input_uses_iid_normal():
    """The < 50-sample branch falls back to plain normal — should still
    accept the rng parameter."""
    rng = np.random.default_rng(7)
    ref = np.array([1.0, 1.1, 0.9, 1.05], dtype=np.float32)  # < 50
    noise = generate_matching_noise(ref, 100, rng=rng)
    assert noise.shape == (100,)
    assert np.isfinite(noise).all()


def test_generate_matching_noise_no_rng_decoupled_from_global():
    """Without a seeded rng, two calls produce *different* noise (the
    default is not deterministic) AND seeding the global np.random state has
    no effect."""
    ref = np.random.default_rng(0).normal(0, 1, 1000).astype(np.float32)
    np.random.seed(999)
    a = generate_matching_noise(ref, 200)
    np.random.seed(999)   # the same global state, so noise drawn from it would repeat itself
    b = generate_matching_noise(ref, 200)
    assert not np.allclose(a, b)


def test_redpan_wrapper_refuses_two_stations():
    """A stream of two stations is refused, not cut to the last station."""
    import pytest
    from obspy import Stream, Trace

    from rose.pickers import _RP60Wrapper

    stream = Stream([Trace(np.zeros(100, np.float32), header={"station": sta, "channel": "HH" + comp})
                     for sta in ("AAA", "BBB") for comp in "ZNE"])
    with pytest.raises(ValueError, match="one station"):
        _RP60Wrapper(redpan_obj=None).classify(stream)


def test_redpan_wrapper_refuses_three_traces_of_different_stations():
    """Traces Z, N and E of three stations, or one trace without a channel code,
    are refused, not read as one station."""
    import pytest
    from obspy import Stream, Trace

    from rose.pickers import _RP60Wrapper

    mixed = Stream([Trace(np.zeros(100, np.float32), header={"station": sta, "channel": "HH" + comp})
                    for sta, comp in zip(("AAA", "BBB", "CCC"), "ZNE")])
    no_channel = Stream([Trace(np.zeros(100, np.float32), header={"station": "AAA", "channel": ch})
                         for ch in ("HHZ", "HHN", "")])
    for stream in (mixed, no_channel):
        with pytest.raises(ValueError, match="one station"):
            _RP60Wrapper(redpan_obj=None).classify(stream)


def _three_traces(data):
    from obspy import Stream, Trace
    return Stream([Trace(data[i].copy(), header={"sampling_rate": 100.0, "channel": "HH" + c})
                   for i, c in enumerate("ENZ")])


def test_stream_standardize_finite_input_is_demeaned_and_scaled():
    data = np.random.default_rng(2).normal(3.0, 2.0, (3, 6000)).astype(np.float32)
    out = stream_standardize(_three_traces(data), 6000)
    for tr, x in zip(out, data):
        x = x - x.mean()
        assert np.allclose(tr.data, x / x.std(), atol=1e-5)


def test_stream_standardize_one_bad_sample_stays_local():
    """One NaN or Inf ends at zero and leaves the other samples as they would
    be with that sample set to the mean of the trace."""
    data = np.random.default_rng(2).normal(3.0, 2.0, (3, 6000)).astype(np.float32)
    clean = data.copy()
    for bad in (np.nan, np.inf):
        x = data.copy()
        x[0, 100] = bad
        clean[0, 100] = np.delete(data[0], 100).mean()
        out = stream_standardize(_three_traces(x), 6000)
        ref = stream_standardize(_three_traces(clean), 6000)
        for tr, tr_ref in zip(out, ref):
            assert np.isfinite(tr.data).all()
            assert np.allclose(tr.data, tr_ref.data)
        assert abs(out[0].data[100]) < 1e-5


def test_stream_standardize_trace_without_finite_samples_stays_nan():
    data = np.random.default_rng(2).normal(0.0, 1.0, (3, 6000)).astype(np.float32)
    data[1] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # std and mean of no samples
        out = stream_standardize(_three_traces(data), 6000)
    assert np.isnan(out[1].data).all()
    assert np.isfinite(out[0].data).all() and np.isfinite(out[2].data).all()


def test_pred_postprocess_keeps_an_early_detection():
    """A detection that starts less than mask_err_win after the record start
    keeps its P and S probabilities, and its mask to its last sample."""
    n = 3000
    m = np.zeros(n)
    m[10:500] = 0.9
    p = np.zeros(n)
    p[29:32] = (0.4, 0.8, 0.4)
    s = np.zeros(n)
    s[299:302] = (0.3, 0.7, 0.3)
    rp, rs, rm = pred_postprocess(p, s, m, dt=0.01)
    assert rp.max() == 0.8 and rs.max() == 0.7 and rm.max() == 0.9
    assert np.array_equal(rp[:600], p[:600]) and np.array_equal(rs[:600], s[:600])
    assert np.array_equal(rm, m)


class _StubRedpan:
    """Stand-in for REDPAN: P peaks in the middle of the record."""
    dt = 0.01

    def predict(self, st, postprocess=False):
        n = len(st[0].data)
        p = np.zeros(n, np.float32)
        p[n // 2] = 0.9
        return p, np.zeros(n, np.float32), np.zeros(n, np.float32)


def _zne(sampling_rate=100.0, offsets=(0.0, 0.0, 0.0), lengths=(3000, 3000, 3000)):
    from obspy import Stream, Trace, UTCDateTime
    t0 = UTCDateTime(2020, 1, 1)
    return Stream([Trace(np.zeros(n, np.float32),
                         header={"sampling_rate": sampling_rate, "starttime": t0 + off,
                                 "station": "AAA", "channel": "HH" + comp})
                   for comp, off, n in zip("ZNE", offsets, lengths)])


def test_redpan_wrapper_takes_one_aligned_100hz_station():
    from obspy import UTCDateTime

    from rose.pickers import _RP60Wrapper

    # start times within half a sample of each other count as the same
    out = _RP60Wrapper(_StubRedpan()).classify(_zne(offsets=(0.0, 0.003, 0.0)))
    assert [p.phase for p in out.picks] == ["P"]
    assert out.picks[0].peak_time == UTCDateTime(2020, 1, 1) + 15.0


def test_redpan_wrapper_refuses_other_rates_and_misaligned_traces():
    """RED-PAN-60s reads 100 Hz samples; a stream at another rate, or with
    components that start at different times or have different lengths, is
    refused rather than read as if it were aligned 100 Hz data."""
    import pytest

    from rose.pickers import _RP60Wrapper

    wrapper = _RP60Wrapper(_StubRedpan())
    with pytest.raises(ValueError, match="100 Hz"):
        wrapper.classify(_zne(sampling_rate=50.0))
    with pytest.raises(ValueError, match="same start time"):
        wrapper.classify(_zne(offsets=(0.0, 1.0, 2.0)))
    with pytest.raises(ValueError, match="same start time"):
        wrapper.classify(_zne(lengths=(3000, 2900, 2800)))
