"""Tests for `REDPAN.predict`, with stand-in models, so no checkpoint is needed.

Records longer than one model window are padded with spectrum-matched noise at
both ends before the sliding windows run. Repeat calls on the same record give
the same output, and the padding adds no step in amplitude at the end of the
record that the model could take for an onset. Every sample of a record is
predicted, from records just over one window to strides of one window; NaN and
Inf samples, the single-entry refinement and the postprocessing are tested too.
They need TensorFlow, which `rose.redpan_inference.core` imports; CI installs
the package without it and skips them.
"""
from __future__ import annotations

import numpy as np
import pytest
from obspy import Stream, Trace

pytest.importorskip("tensorflow")

from rose.redpan_inference.core import REDPAN  # noqa: E402

SR = 100.0


def _onset_model(x, training=False):
    """Stand-in for the network: P rises with the jump in 1-s power around each sample.

    The output depends smoothly on the input, so different padding noise gives a
    different P curve.
    """
    x = np.asarray(x, dtype=np.float64)
    b, n, _ = x.shape
    k = int(SR)
    power = np.pad((x ** 2).mean(axis=-1), ((0, 0), (1, 0)))
    mean_1s = (np.cumsum(power, axis=1)[:, k:] - np.cumsum(power, axis=1)[:, :-k]) / k
    ratio = np.ones((b, n))
    ratio[:, k:n - k + 1] = (mean_1s[:, k:] + 1e-12) / (mean_1s[:, :n - 2 * k + 1] + 1e-12)
    p = np.clip(np.abs(np.log10(ratio)) / 2.0, 0.0, 1.0)
    return np.stack([p, np.zeros_like(p)], axis=-1).astype(np.float32)


def _stream(data: np.ndarray) -> Stream:
    return Stream([Trace(data=data[:, i].astype(np.float32),
                         header={"sampling_rate": SR, "channel": f"HH{c}"})
                   for i, c in enumerate("ENZ")])


def _record(end: str) -> np.ndarray:
    """120 s of noise with an onset at 30 s; `end` sets what the record ends in."""
    rng = np.random.default_rng(3)
    data = rng.normal(0.0, 1.0, (12000, 3))
    data[3000:] *= 10.0                      # the onset, then loud to the end
    if end == "zeros":                       # like STEAD noise: data, then a zero tail
        data[3000:] = 0.0
        data[:3000] = rng.normal(0.0, 1.0, (3000, 3))
    return data


def _picker(**kwargs) -> REDPAN:
    return REDPAN(model=_onset_model, pred_npts=6000, dt=1.0 / SR,
                  pred_interval_sec=10.0, batch_size=8,
                  use_compiled_infer=False, **kwargs)


def test_predict_long_record_is_repeatable():
    st = _stream(_record("loud"))
    rp = _picker()
    first, second = rp.predict(st), rp.predict(st)
    for a, b in zip(first, second):
        assert np.array_equal(a, b)
    # A new picker with the same seed gives the same output too.
    for a, b in zip(first, _picker().predict(st)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("end", ["loud", "zeros"])
def test_predict_long_record_has_no_onset_at_the_record_end(end):
    p, s, m = _picker().predict(_stream(_record(end)))
    assert p.shape == s.shape == m.shape == (12000,)
    assert p[2900:3100].max() > 0.5          # the real onset at 30 s is found
    assert p[-300:].max() < 0.2              # nothing in the last 3 s
    assert p[:300].max() < 0.2               # nor in the first 3 s


def _const_model(p=0.5, s=0.25, m=0.5):
    """Stand-in returning the same P, S and detection probability everywhere."""
    def model(x, training=False):
        b, n, _ = np.asarray(x).shape
        picks = np.stack([np.full((b, n), p), np.full((b, n), s), np.full((b, n), 1 - p - s)], -1)
        masks = np.stack([np.full((b, n), m), np.full((b, n), 1 - m)], -1)
        return picks.astype(np.float32), masks.astype(np.float32)
    return model


def _const_picker(**kwargs) -> REDPAN:
    return REDPAN(model=_const_model(), pred_npts=6000, dt=1.0 / SR,
                  pred_interval_sec=kwargs.pop("pred_interval_sec", 10.0),
                  batch_size=8, use_compiled_infer=False, **kwargs)


def _noise(n: int) -> np.ndarray:
    return np.random.default_rng(5).normal(0.0, 1.0, (n, 3))


@pytest.mark.parametrize("n", [6001, 6050, 6100, 6101])
def test_predict_record_just_over_one_window_is_predicted_to_its_end(n):
    """A record a little longer than 60 s goes through the padded sliding
    windows, so its last samples are predicted, not set to zero."""
    p, s, m = _const_picker().predict(_stream(_noise(n)))
    assert p.shape == (n,)
    assert np.allclose(p, 0.5) and np.allclose(s, 0.25) and np.allclose(m, 0.5)


@pytest.mark.parametrize("interval", [0.0, 60.01, 90.0])
def test_a_stride_that_would_skip_samples_is_refused(interval):
    with pytest.raises(ValueError, match="pred_interval_sec"):
        _const_picker(pred_interval_sec=interval)


def test_a_stride_of_one_window_covers_every_sample():
    p, _, _ = _const_picker(pred_interval_sec=60.0).predict(_stream(_noise(30000)))
    assert np.allclose(p, 0.5)


def _position_model(x, training=False):
    """Stand-in whose P and S at each sample are the position of that sample in
    its window, with a detection probability of 0.5 everywhere."""
    b, n, _ = np.asarray(x).shape
    pos = np.broadcast_to(np.arange(n, dtype=np.float32) / n, (b, n))
    picks = np.stack([pos, pos, 1.0 - pos], -1)
    masks = np.stack([np.full((b, n), 0.5), np.full((b, n), 0.5)], -1)
    return picks.astype(np.float32), masks.astype(np.float32)


@pytest.mark.parametrize("n", [3000, 7000, 20000])
def test_single_entry_refinement_on_a_detection_longer_than_the_window(n):
    """The detection covers the whole record, so the single-entry window starts
    at its first sample. Its output replaces the first window, and the rest of a
    longer record keeps the sliding output."""
    rp = REDPAN(model=_position_model, pred_npts=6000, dt=1.0 / SR, pred_interval_sec=10.0,
                batch_size=8, use_compiled_infer=False)
    st = _stream(_noise(n))
    base = rp.predict(st)
    p, s, m = rp.predict(st, use_single_entry_refined=True)
    k = min(n, 6000)
    assert p.shape == (n,)
    assert np.array_equal(p[:k], np.arange(k, dtype=np.float32) / 6000)
    assert np.array_equal(p[k:], base[0][k:])
    if n > 6000:   # the sliding output, a mean over windows, differs from one window
        assert not np.allclose(base[0][:k], p[:k])


def test_refinement_keeps_the_sliding_output_where_the_refined_mask_is_lower():
    """By default a refined segment with a lower mean detection probability is
    not used; with keep_if_refined_mask_lower=False it is."""
    rp = _const_picker()   # detection probability 0.5
    n = 20000
    st = _stream(_noise(n))
    zeros = np.zeros(n, np.float32)
    high = np.full(n, 0.9, np.float32)
    kept = rp._apply_single_entry_refinement(st, zeros, zeros, high)
    used = rp._apply_single_entry_refinement(st, zeros, zeros, high, keep_if_refined_mask_lower=False)
    assert not kept[0].any() and not kept[3][0]["applied"]
    assert np.allclose(used[0][:6000], 0.5) and not used[0][6000:].any()


def _amplitude_model(x, training=False):
    """Stand-in whose P at each sample follows the E input at that sample."""
    x = np.asarray(x, dtype=np.float32)
    p = np.clip(np.abs(x[:, :, 0]) / 10.0, 0.0, 1.0)
    return (np.stack([p, p, 1.0 - p], -1).astype(np.float32),
            np.stack([p, 1.0 - p], -1).astype(np.float32))


@pytest.mark.parametrize("n", [6000, 20000])
def test_one_nan_sample_does_not_spoil_the_record(n):
    """A NaN sample gives the output of the record with that sample set to the
    mean of its trace, in the one-window path and in the sliding windows."""
    data = _noise(n).astype(np.float32)
    bad = data.copy()
    bad[n // 2, 0] = np.nan
    data[n // 2, 0] = np.delete(data[:, 0], n // 2).mean()
    rp = REDPAN(model=_amplitude_model, pred_npts=6000, dt=1.0 / SR, pred_interval_sec=10.0,
                batch_size=8, use_compiled_infer=False)
    st = _stream(bad)
    got = rp.predict(st)
    want = rp.predict(_stream(data))
    for a, b in zip(got, want):
        assert np.array_equal(a, b)
    assert np.isnan(st[0].data[n // 2])      # the input stream is not changed


@pytest.mark.parametrize("n", [4530, 6000, 20000])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_channel_without_finite_samples_gives_zero_probabilities(n, bad):
    """Such a record has nothing to read in any window, also when a record
    shorter than one window is padded with zeros."""
    data = _noise(n)
    data[:, 1] = bad
    p, s, m = _const_picker().predict(_stream(data))
    assert p.shape == s.shape == m.shape == (n,)
    assert not p.any() and not s.any() and not m.any()


def test_postprocess_keeps_probabilities_only_around_detections():
    """postprocess=True runs picks.pred_postprocess with its defaults; a flat
    output has no P or S peak, so nothing is kept."""
    rp = _const_picker()
    st = _stream(_noise(6000))
    assert np.allclose(rp.predict(st)[0], 0.5)
    assert not any(a.any() for a in rp.predict(st, postprocess=True))
