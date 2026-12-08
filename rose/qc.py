"""Waveform quality control for the RoSE dataset.

Reusable functions for detecting bad waveforms (clipping, gaps, dead
channels, spikes) and computing trace-level SNR. Each function returns a
dict with the detection result and diagnostic values.
"""

from __future__ import annotations

import numpy as np


def detect_clipping(
    data: np.ndarray, n_consecutive: int = 5, edge_fraction: float = 0.001
) -> dict:
    """Detect clipping: sustained flatlines near the min/max of the trace.

    A trace is clipped when the sensor or digitizer saturates, producing a
    flat rail at the positive or negative extreme.

    Parameters
    ----------
    data : 1-D array
    n_consecutive : int
        Minimum number of consecutive samples within ``edge_fraction`` of the data range from the maximum, or
        from the minimum, to flag as clipped (the samples need not be identical).
    edge_fraction : float
        Fraction of the data range that defines "near min/max".

    Returns
    -------
    dict with keys:
        clipped : bool
        n_clipped_samples : int
        clip_fraction : float (0..1)
        clip_segments : list of (start, end) index tuples
    """
    if len(data) == 0:
        return {
            "clipped": False,
            "n_clipped_samples": 0,
            "clip_fraction": 0.0,
            "clip_segments": [],
        }
    dmin, dmax = float(np.nanmin(data)), float(np.nanmax(data))
    rng = dmax - dmin
    if rng == 0:
        return {
            "clipped": True,
            "n_clipped_samples": len(data),
            "clip_fraction": 1.0,
            "clip_segments": [(0, len(data))],
        }

    threshold = edge_fraction * rng
    near_max = data >= (dmax - threshold)
    near_min = data <= (dmin + threshold)

    # Runs are counted on each rail separately, so a signal that swings between the rails is not a clip.
    segments = []
    n_clip = 0
    for rail in (near_max, near_min):
        i = 0
        while i < len(rail):
            if not rail[i]:
                i += 1
                continue
            j = i
            while j < len(rail) and rail[j]:
                j += 1
            if (j - i) >= n_consecutive:
                segments.append((i, j))
                n_clip += j - i
            i = j
    segments.sort()

    return {
        "clipped": n_clip > 0,
        "n_clipped_samples": n_clip,
        "clip_fraction": n_clip / len(data),
        "clip_segments": segments,
    }


def detect_dead_channel(data: np.ndarray, std_threshold: float = 1e-10) -> dict:
    """Detect dead/constant channels (zero or near-zero variance, or no finite sample)."""
    finite = np.asarray(data, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return {"dead": True, "std": 0.0 if len(data) == 0 else float("nan")}
    std = float(np.std(finite))
    is_dead = std < std_threshold or bool(np.all(finite == finite[0]))
    return {"dead": is_dead, "std": std}


def detect_gaps(
    data: np.ndarray, min_gap_samples: int = 10, zero_threshold: float = 1e-15
) -> dict:
    """Detect zero-filled gaps (instrument dropouts or padding artifacts).

    A gap is a run of near-zero samples in the interior of the trace (not
    counting the first/last few samples which may be legitimate).
    """
    if len(data) == 0:
        return {
            "has_gaps": False,
            "n_gap_samples": 0,
            "gap_fraction": 0.0,
            "gap_segments": [],
        }
    is_zero = np.abs(data) < zero_threshold
    segments = []
    n_gap = 0
    margin = min(50, len(data) // 10)
    interior = is_zero.copy()
    interior[:margin] = False
    if margin > 0:
        interior[-margin:] = False

    i = 0
    while i < len(interior):
        if interior[i]:
            j = i
            while j < len(interior) and interior[j]:
                j += 1
            if (j - i) >= min_gap_samples:
                segments.append((i, j))
                n_gap += j - i
            i = j
        else:
            i += 1

    return {
        "has_gaps": n_gap > 0,
        "n_gap_samples": n_gap,
        "gap_fraction": n_gap / len(data),
        "gap_segments": segments,
    }


def detect_spikes(
    data: np.ndarray,
    mad_threshold: float = 50.0,
    max_width_samples: int = 3,
    context_samples: int = 10,
) -> dict:
    """Detect anomalous instrument spikes via MAD + isolation check.

    A sample is a candidate spike if |x - median| > mad_threshold * MAD.
    Candidates are then filtered: only **isolated** transients count as
    spikes — runs no wider than ``max_width_samples`` whose neighbours
    (``context_samples`` on each side) all stay below half the threshold.
    The width test alone is not enough: the peaks of an oscillating
    earthquake signal also cross the threshold in short runs, but their
    neighbours are large too. This avoids flagging the earthquake signal
    itself while catching single-sample or few-sample digitizer glitches.

    Parameters
    ----------
    mad_threshold : float
        Multiplier on the MAD for outlier detection. Default 50 is
        appropriate for broadband seismic data containing earthquake signals.
    max_width_samples : int
        Maximum contiguous run of outlier samples to be considered a spike.
        Longer runs are earthquake energy, not instrument artefacts.
    context_samples : int
        Neighbours checked on each side of a run; any of them above half the
        threshold makes the run part of the signal, not a spike.
    """
    if len(data) == 0:
        return {
            "has_spikes": False,
            "n_spikes": 0,
            "spike_fraction": 0.0,
            "spike_indices": np.array([], dtype=np.intp),
            "mad": 0.0,
        }
    median = float(np.nanmedian(data))
    mad = float(np.nanmedian(np.abs(data - median)))
    if mad == 0:
        # More than half the samples equal the median (padding, a flat record): no scale to test against.
        return {
            "has_spikes": False,
            "n_spikes": 0,
            "spike_fraction": 0.0,
            "spike_indices": np.array([], dtype=np.intp),
            "mad": 0.0,
        }
    deviation = np.abs(data - median) / mad
    outlier_mask = deviation > mad_threshold

    spike_indices: list[int] = []
    i = 0
    while i < len(outlier_mask):
        if outlier_mask[i]:
            j = i
            while j < len(outlier_mask) and outlier_mask[j]:
                j += 1
            neighbours = np.concatenate(
                [deviation[max(0, i - context_samples):i], deviation[j:j + context_samples]]
            )
            if (j - i) <= max_width_samples and not np.any(neighbours >= 0.5 * mad_threshold):
                spike_indices.extend(range(i, j))
            i = j
        else:
            i += 1

    indices = np.array(spike_indices, dtype=np.intp)
    return {
        "has_spikes": len(indices) > 0,
        "n_spikes": len(indices),
        "spike_fraction": len(indices) / len(data),
        "spike_indices": indices,
        "mad": mad,
    }


def compute_snr(
    data: np.ndarray,
    sr: float,
    phase_sample: int,
    noise_window_s: float = 5.0,
    signal_window_s: float = 5.0,
) -> dict:
    """Compute SNR as the ratio of RMS amplitude in post-arrival vs pre-arrival windows.

    The windows are used as given: remove the mean or filter the trace first. The released label SNR is
    ``label_snr_db``."""
    data = np.asarray(data, dtype=np.float64)
    noise_n = int(noise_window_s * sr)
    signal_n = int(signal_window_s * sr)

    noise_start = max(0, phase_sample - noise_n)
    noise_end = phase_sample
    signal_start = phase_sample
    signal_end = min(len(data), phase_sample + signal_n)

    if noise_end <= noise_start or signal_end <= signal_start:
        return {
            "snr": np.nan,
            "snr_db": np.nan,
            "noise_rms": np.nan,
            "signal_rms": np.nan,
        }

    noise_rms = float(np.sqrt(np.nanmean(data[noise_start:noise_end] ** 2)))
    signal_rms = float(np.sqrt(np.nanmean(data[signal_start:signal_end] ** 2)))

    if noise_rms == 0:
        snr = np.inf if signal_rms > 0 else np.nan
        snr_db = snr
    else:
        snr = signal_rms / noise_rms
        snr_db = 20.0 * np.log10(snr)

    return {
        "snr": snr,
        "snr_db": snr_db,
        "noise_rms": noise_rms,
        "signal_rms": signal_rms,
    }



def _longest_equal_run(x: np.ndarray) -> int:
    """Length of the longest run of equal consecutive samples."""
    if len(x) == 0:
        return 0
    change = np.flatnonzero(np.diff(x) != 0)
    edges = np.concatenate(([-1], change, [len(x) - 1]))
    return int(np.max(np.diff(edges)))


def label_snr_db(
    waveform: np.ndarray,
    sample: int,
    sampling_rate: float = 100.0,
    window_s: float = 5.0,
    highpass_hz: float = 1.0,
    min_lead_s: float = 10.0,
    flat_run: int = 100,
) -> dict:
    """SNR of a phase label as released from data version 8 (``trace_p_snr_db``, ``trace_s_snr_db``).

    For each component of the released trace (3 x npts, counts): subtract its mean over the whole trace, apply a
    4th order Butterworth high-pass at ``highpass_hz`` in one forward pass over the whole trace (no taper), and take
    RMS(signal) / RMS(noise), with the noise window the ``window_s`` seconds before the label sample and the signal
    window the ``window_s`` seconds from it. A component counts only if neither raw window (before the filter) holds
    ``flat_run`` or more equal samples in a row and its noise RMS is above zero. The value is 20 log10 of the
    largest ratio of the components that count.

    The label gets no value (``snr_db`` NaN, ``reason`` set) when the sample is earlier than ``min_lead_s`` after
    the trace start, when the noise window starts before the trace or the signal window passes the trace end
    (``window``), when no component counts
    (``no_component``), or when the result is not finite (``not_finite``).

    Returns a dict with ``snr_db``, ``reason`` ("" when a value is given), ``n_components`` (components that count),
    ``ratios`` (per component, NaN where it does not count) and ``left_out`` (per component: "" when it counts,
    "flat" for a run of equal samples, "zero_noise" for a noise RMS of zero, "window" when no window was taken).
    """
    from scipy.signal import butter, sosfilt

    x = np.asarray(waveform, dtype=np.float64)
    n = x.shape[-1]
    w = int(round(window_s * sampling_rate))
    k = int(sample)
    ratios = np.full(x.shape[0], np.nan)
    left_out = ["window"] * x.shape[0]
    if k < max(int(round(min_lead_s * sampling_rate)), w) or k + w > n:
        return {"snr_db": np.nan, "reason": "window", "n_components": 0, "ratios": ratios, "left_out": left_out}
    sos = butter(4, highpass_hz, btype="highpass", fs=sampling_rate, output="sos")
    for c in range(x.shape[0]):
        if _longest_equal_run(x[c, k - w:k]) >= flat_run or _longest_equal_run(x[c, k:k + w]) >= flat_run:
            left_out[c] = "flat"
            continue
        y = sosfilt(sos, x[c] - x[c].mean())
        noise = float(np.sqrt(np.mean(y[k - w:k] ** 2)))
        signal = float(np.sqrt(np.mean(y[k:k + w] ** 2)))
        if noise > 0:
            ratios[c] = signal / noise
            left_out[c] = ""
        else:
            left_out[c] = "zero_noise"
    used = int(np.isfinite(ratios).sum())
    if used == 0:
        return {"snr_db": np.nan, "reason": "no_component", "n_components": 0, "ratios": ratios, "left_out": left_out}
    db = 20.0 * np.log10(np.nanmax(ratios))
    if not np.isfinite(db):
        return {"snr_db": np.nan, "reason": "not_finite", "n_components": used, "ratios": ratios,
                "left_out": left_out}
    return {"snr_db": float(db), "reason": "", "n_components": used, "ratios": ratios, "left_out": left_out}


def format_snr_db(value: float) -> str:
    """Text of a released SNR in dB: one decimal, empty for NaN, never ``-0.0``."""
    if value is None or not np.isfinite(value):
        return ""
    t = f"{value:.1f}"
    return "0.0" if t == "-0.0" else t


def quality_report(
    data: np.ndarray, sr: float, phase_sample: int | None = None
) -> dict:
    """Run all QC checks and return a combined report."""
    report = {
        "clipping": detect_clipping(data),
        "dead": detect_dead_channel(data),
        "gaps": detect_gaps(data),
        "spikes": detect_spikes(data),
    }
    if phase_sample is not None and phase_sample > 0:
        report["snr"] = compute_snr(data, sr, phase_sample)

    n_issues = sum(
        [
            report["clipping"]["clipped"],
            report["dead"]["dead"],
            report["gaps"]["has_gaps"],
            report["spikes"]["has_spikes"],
        ]
    )
    report["pass"] = n_issues == 0
    report["n_issues"] = n_issues
    return report
