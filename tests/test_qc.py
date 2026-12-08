"""Tests for `rose.qc` waveform quality-control primitives."""
from __future__ import annotations

import numpy as np
import pytest

from rose import qc


def test_detect_clipping_clean_trace_is_unflagged():
    rng = np.random.default_rng(0)
    data = rng.standard_normal(2000)
    result = qc.detect_clipping(data)
    assert not result["clipped"]
    assert result["n_clipped_samples"] == 0
    assert result["clip_fraction"] == 0.0
    assert result["clip_segments"] == []


def test_detect_clipping_flags_long_rail():
    data = np.linspace(-1.0, 1.0, 1000)
    # Rail at +1 for 200 samples
    data[300:500] = 1.0
    result = qc.detect_clipping(data, n_consecutive=5)
    assert result["clipped"]
    assert result["n_clipped_samples"] >= 200
    # The detected segment must contain the injected rail
    starts = [s for s, _ in result["clip_segments"]]
    ends = [e for _, e in result["clip_segments"]]
    assert any(s <= 300 and e >= 500 for s, e in zip(starts, ends))


def test_detect_clipping_empty_input():
    result = qc.detect_clipping(np.array([]))
    assert not result["clipped"]
    assert result["n_clipped_samples"] == 0


def test_detect_clipping_constant_trace_is_fully_clipped():
    result = qc.detect_clipping(np.zeros(100))
    assert result["clipped"]
    assert result["clip_fraction"] == 1.0


def test_detect_dead_channel_flags_zero_variance():
    assert qc.detect_dead_channel(np.zeros(500))["dead"]
    assert qc.detect_dead_channel(np.full(500, 3.14))["dead"]


def test_detect_dead_channel_passes_active_signal():
    rng = np.random.default_rng(1)
    data = rng.standard_normal(500)
    result = qc.detect_dead_channel(data)
    assert not result["dead"]
    assert result["std"] > 0.1


def test_detect_gaps_zero_run_in_interior():
    rng = np.random.default_rng(2)
    data = rng.standard_normal(2000) * 0.5
    data[600:900] = 0.0
    result = qc.detect_gaps(data, min_gap_samples=50)
    assert result["has_gaps"]
    assert result["n_gap_samples"] >= 200


def test_detect_gaps_ignores_edge_zeros():
    # Trailing zeros within margin must NOT be flagged
    data = np.concatenate([np.ones(2000), np.zeros(20)])
    result = qc.detect_gaps(data, min_gap_samples=10)
    assert not result["has_gaps"]


def test_detect_spikes_isolated_transient():
    rng = np.random.default_rng(3)
    data = rng.standard_normal(2000) * 0.5
    # Inject a single-sample spike well above MAD threshold
    data[1000] = 500.0
    result = qc.detect_spikes(data, mad_threshold=10.0, max_width_samples=3)
    assert result["has_spikes"]
    assert 1000 in result["spike_indices"]


def test_detect_spikes_ignores_wide_earthquake_signal():
    rng = np.random.default_rng(4)
    data = rng.standard_normal(2000) * 0.5
    # Wide coherent burst (earthquake-like): exceeds threshold but is wide
    data[800:1000] = 50.0
    result = qc.detect_spikes(data, mad_threshold=10.0, max_width_samples=3)
    assert not result["has_spikes"]


def test_detect_spikes_ignores_oscillating_earthquake_signal():
    """The peaks of an oscillating arrival cross the threshold in short runs;
    they are signal, not spikes. A glitch in the quiet part is still found."""
    rng = np.random.default_rng(7)
    sr = 100.0
    data = rng.standard_normal(6000) * 0.5
    t = np.arange(800) / sr
    data[2000:2800] += 30.0 * np.sin(2 * np.pi * 7.0 * t) * np.exp(-t / 3.0)
    result = qc.detect_spikes(data, mad_threshold=50.0)
    assert not result["has_spikes"]

    data[4500] = 500.0
    result = qc.detect_spikes(data, mad_threshold=50.0)
    assert result["spike_indices"].tolist() == [4500]


def test_compute_snr_known_ratio():
    sr = 100.0
    n_pre = int(5 * sr)
    n_post = int(5 * sr)
    rng = np.random.default_rng(5)
    pre = rng.standard_normal(n_pre) * 1.0    # unit RMS noise
    post = rng.standard_normal(n_post) * 10.0  # ~10x RMS signal
    data = np.concatenate([pre, post])
    result = qc.compute_snr(data, sr=sr, phase_sample=n_pre)
    assert result["snr"] == pytest.approx(10.0, rel=0.3)
    assert result["snr_db"] == pytest.approx(20.0, abs=2.0)


def test_compute_snr_returns_nan_when_window_invalid():
    result = qc.compute_snr(np.zeros(10), sr=100.0, phase_sample=0)
    assert np.isnan(result["snr"])


def test_quality_report_pass_on_clean_trace():
    rng = np.random.default_rng(6)
    sr = 100.0
    data = rng.standard_normal(int(60 * sr)) * 0.1
    report = qc.quality_report(data, sr=sr, phase_sample=int(30 * sr))
    assert report["pass"]
    assert report["n_issues"] == 0
    assert "snr" in report


def test_quality_report_flags_dead_channel():
    report = qc.quality_report(np.zeros(1000), sr=100.0)
    assert not report["pass"]
    assert report["dead"]["dead"]


def _label_trace(seed=0, n=6000, k=3000, gain=10.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(3, n))
    x[:, k:k + 500] *= gain
    return x


def test_label_snr_db_known_ratio():
    """A tenfold amplitude in the 5 s after the label gives about 20 dB."""
    r = qc.label_snr_db(_label_trace(), 3000)
    assert r["reason"] == "" and r["n_components"] == 3
    assert r["snr_db"] == pytest.approx(20.0, abs=1.5)
    assert qc.format_snr_db(r["snr_db"]) == f"{r['snr_db']:.1f}"


def test_label_snr_db_needs_10_s_before_and_5_s_after():
    x = _label_trace()
    assert qc.label_snr_db(x, 999)["reason"] == "window"
    assert qc.label_snr_db(x, 1000)["reason"] == ""
    # with no lead required, the 5 s noise window must still fit in the trace
    assert qc.label_snr_db(x, 200, min_lead_s=0.0)["reason"] == "window"
    assert qc.label_snr_db(x, 500, min_lead_s=0.0)["reason"] == ""
    assert qc.label_snr_db(x, 5500)["reason"] == ""
    assert qc.label_snr_db(x, 5501)["reason"] == "window"


def test_label_snr_db_leaves_out_flat_components():
    """A run of 100 equal samples in a window (padding, a dead channel) removes that component."""
    x = _label_trace()
    x[0, 2600:2700] = 5.0
    r = qc.label_snr_db(x, 3000)
    assert r["left_out"] == ["flat", "", ""] and r["n_components"] == 2
    x[:, 2500:3000] = 0.0
    r = qc.label_snr_db(x, 3000)
    assert r["reason"] == "no_component" and np.isnan(r["snr_db"])


def test_format_snr_db():
    assert qc.format_snr_db(float("nan")) == ""
    assert qc.format_snr_db(-0.04) == "0.0"
    assert qc.format_snr_db(12.345) == "12.3"


def test_detect_clipping_alternating_rails_is_not_clipped():
    data = np.tile([-1.0, 1.0], 200)
    assert not qc.detect_clipping(data, n_consecutive=5)["clipped"]


def test_all_nan_channel_is_dead_and_fails_the_report():
    data = np.full(100, np.nan)
    assert qc.detect_dead_channel(data)["dead"]
    assert not qc.quality_report(data, 100.0)["pass"]


def test_compute_snr_integer_input_and_silent_windows():
    data = np.array([200] * 5 + [400] * 5, dtype=np.int16)
    assert abs(qc.compute_snr(data, 1.0, 5)["snr_db"] - 20 * np.log10(2)) < 1e-9
    assert np.isnan(qc.compute_snr(np.zeros(10), 1.0, 5)["snr_db"])
