#!/usr/bin/env python3
"""
Utility Functions for REDPAN
=============================

Standardization and spectrum-matched noise-padding helpers used by
`core.REDPAN`.

Vendored (minimal subset) from https://github.com/tso1257771/RED-PAN
under its MIT license; relicensed under the RoSE repo's MIT LICENSE.
"""

import numpy as np


def sac_len_complement(wf, max_length=None, pad_mode='noise'):
    """
    Complement SAC data into the same length with configurable padding.
    
    Args:
        wf: ObsPy Stream object
        max_length: Target length (if None, uses max trace length)
        pad_mode: Padding method for shorter traces
            - 'noise': Spectrum-matched background noise (default)
            - 'repeat_last': Repeat last sample value (original behavior)
            - 'zero': Zero padding
            
    Returns:
        Stream with all traces padded to max_length
    """

    if not wf or len(wf) == 0:
        return wf
    
    # Determine target length efficiently
    if max_length is None:
        max_length = max((len(trace.data) for trace in wf), default=0)
        if max_length == 0:
            return wf
    
    # Process traces in-place for memory efficiency
    for trace in wf:
        current_len = len(trace.data)
        
        if current_len == max_length:
            continue
        elif current_len == 0:
            trace.data = np.zeros(max_length, dtype=trace.data.dtype)
        elif current_len < max_length:
            pad_npts = max_length - current_len
            
            if pad_mode == 'noise':
                # Generate spectrum-matched noise for padding
                reference_signal = find_reference_signal(trace.data)
                pad_data = generate_matching_noise(reference_signal, pad_npts)
                trace.data = np.concatenate([trace.data, pad_data.astype(trace.data.dtype)])
            elif pad_mode == 'zero':
                trace.data = np.concatenate([
                    trace.data,
                    np.zeros(pad_npts, dtype=trace.data.dtype)
                ])
            else:  # 'repeat_last' or default fallback
                last_val = trace.data[-1] if current_len > 0 else 0
                trace.data = np.concatenate([
                    trace.data, 
                    np.full(pad_npts, last_val, dtype=trace.data.dtype)
                ])
        else:
            trace.data = trace.data[:max_length]
    
    # Clean up any temporary arrays
    return wf

def stream_standardize(st, data_length):
    """
    input: obspy.stream object (raw data)
    output: obspy.stream object (standardized)

    NaN and Inf samples are set to the mean of the finite samples of their
    trace before the demean, so they end at zero and the rest of the trace
    keeps its values. A trace with no finite sample stays NaN.
    """
    data_len = [len(i.data) for i in st]
    check_len = np.array_equal(data_len, np.repeat(data_length, 3))
    if not check_len:
        st = sac_len_complement(st, max_length=data_length)

    for s in st:
        bad = ~np.isfinite(s.data)
        if bad.any() and not bad.all():
            s.data[bad] = s.data[~bad].mean()
    st = st.detrend("demean")
    for s in st:
        data_valid = s.data[~np.isnan(s.data) & ~np.isinf(s.data)]
        data_std = np.std(data_valid)
        if data_std == 0:
            data_std = 1
        s.data /= data_std
        s.data[np.isinf(s.data)] = data_valid.mean()
        s.data[np.isnan(s.data)] = data_valid.mean()
    return st


def generate_matching_noise(reference_signal, output_length, rng=None):
    """
    Generate noise that matches the spectral characteristics of reference_signal.
    Uses spectral shaping to create realistic seismic background noise.

    Args:
        reference_signal: Array of reference waveform data
        output_length: Length of output noise array
        rng: Optional `np.random.Generator` for reproducible noise. When
             None (default), uses `np.random.default_rng()` — a fresh
             generator each call, independent of the global `np.random`
             state, so other uses of that state do not change the noise.

    Returns:
        Noise array with matched spectral characteristics
    """
    if rng is None:
        rng = np.random.default_rng()
    if len(reference_signal) < 50:
        return rng.normal(np.mean(reference_signal),
                          max(np.std(reference_signal), 1e-6), output_length)

    ref_fft = np.fft.rfft(reference_signal)
    ref_amplitude = np.abs(ref_fft)
    white_noise = rng.normal(0, 1, output_length)
    noise_fft = np.fft.rfft(white_noise)
    
    ref_freqs = np.linspace(0, 1, len(ref_amplitude))
    noise_freqs = np.linspace(0, 1, len(noise_fft))
    interp_amplitude = np.interp(noise_freqs, ref_freqs, ref_amplitude)
    
    shaped_fft = noise_fft * interp_amplitude / (np.abs(noise_fft) + 1e-10)
    shaped_noise = np.fft.irfft(shaped_fft, n=output_length)
    
    shaped_noise = shaped_noise - np.mean(shaped_noise)
    if np.std(shaped_noise) > 1e-10:
        shaped_noise = shaped_noise / np.std(shaped_noise) * np.std(reference_signal)
    shaped_noise = shaped_noise + np.mean(reference_signal)
    
    return shaped_noise


def find_reference_signal(wf_data, window_size=500, max_search=5000, min_unique=300):
    """
    Find a non-flat reference region in waveform data for noise generation.
    
    Args:
        wf_data: Waveform data array
        window_size: Size of window to check
        max_search: Maximum samples to search
        min_unique: Minimum unique values to consider non-flat
        
    Returns:
        Reference signal array
    """
    for start_idx in range(0, min(len(wf_data) - window_size, max_search), 100):
        sample_window = wf_data[start_idx:start_idx + window_size]
        n_unique = len(np.unique(np.round(sample_window, decimals=4)))
        if n_unique > min_unique:
            return sample_window
    
    # Fallback: use beginning of data
    return wf_data[:window_size] if len(wf_data) >= window_size else wf_data
