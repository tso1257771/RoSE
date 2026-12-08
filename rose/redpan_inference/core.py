#!/usr/bin/env python3
"""
Core REDPAN Implementation
=========================

REDPAN class for continuous seismic phase picking. SeisBench-style
direct array accumulation over sliding windows, with spectrum-matched
noise padding for time alignment at the trace boundaries. Each pad is
matched to its own end of the record and drawn from a seeded generator,
so the same record always gives the same output.

Vendored (minimal subset) from https://github.com/tso1257771/RED-PAN
under its MIT license; relicensed under the RoSE repo's MIT LICENSE.
"""

import gc
import logging
import numpy as np
import tensorflow as tf
from copy import deepcopy
from typing import List, Tuple
from obspy import Stream
from obspy.signal.trigger import trigger_onset
from obspy.signal.util import smooth
from .utils import (
    stream_standardize, generate_matching_noise, find_reference_signal
)
from .picks import pred_postprocess

logger = logging.getLogger(__name__)


class REDPAN:
    """
    True SeisBench-style RED-PAN implementation with direct array accumulation
    
    Uses spectrum-matched noise padding to ensure proper time alignment
    in sliding window predictions.
    """
    
    def __init__(self,
                 model,
                 pred_npts: int = 6000,
                 dt: float = 0.01,
                 pred_interval_sec: float = 10.0,
                 batch_size: int = 32,
                 use_compiled_infer: bool = True,
                 jit_compile: bool = False,
                 accumulation_mode: str = "loop",
                 seed: int | None = 0):
        """
        Initialize the RED-PAN picker

        Args:
            model: TensorFlow model for prediction
            pred_npts: Model input length (samples)
            dt: Sample interval (seconds)
            pred_interval_sec: Sliding window step (seconds), more than 0 and
                at most one window (pred_npts * dt), so that every sample of
                a long record is predicted
            batch_size: Batch size for prediction
            seed: Seed for the spectrum-matched padding noise of records
                longer than one window. The generator is re-seeded on every
                call, so repeat calls on the same record give the same
                output. None draws fresh noise on every call, and the
                predictions then change slightly from run to run.
        """
        self.model = model
        self.pred_npts = pred_npts
        self.dt = dt
        self.pred_interval_sec = pred_interval_sec
        self.batch_size = batch_size
        self.use_compiled_infer = bool(use_compiled_infer)
        self.jit_compile = bool(jit_compile)
        self.accumulation_mode = str(accumulation_mode).lower()
        if self.accumulation_mode not in {"loop", "addat"}:
            raise ValueError("accumulation_mode must be one of: loop, addat")
        self.seed = seed
        
        # Calculate prediction interval in samples
        self.pred_interval_pt = int(round(pred_interval_sec / dt))
        if not 0 < self.pred_interval_pt <= self.pred_npts:
            raise ValueError(
                f"pred_interval_sec must be more than 0 and at most one window "
                f"({self.pred_npts * dt:g} s), got {pred_interval_sec}")

        # Keyword arguments of picks.pred_postprocess for predict(postprocess=True);
        # None uses its defaults.
        self.postprocess_config = None

        # Use uniform weights for accumulation (matches legacy median filter)
        self.position_weights = np.ones(self.pred_npts, dtype=np.float32)

        self._compiled_infer = None
        if self.use_compiled_infer:
            try:
                self._build_compiled_infer()
            except Exception as e:
                logger.warning(
                    "Failed to build compiled inference graph; falling back to eager mode. "
                    f"reason={e}"
                )
                self.use_compiled_infer = False
                self._compiled_infer = None
        
        gc.collect()
        
        logger.info(f"REDPAN initialized: pred_npts={pred_npts}, "
                   f"pred_interval_sec={pred_interval_sec}, batch_size={batch_size}")

    def _build_compiled_infer(self):
        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=(None, self.pred_npts, 3), dtype=tf.float32)
            ],
            reduce_retracing=True,
            jit_compile=self.jit_compile,
        )
        def _infer(x):
            return self.model(x, training=False)

        self._compiled_infer = _infer
    
    def _pad_stream_with_noise(self, wf: Stream, pad_npts: int) -> Stream:
        """
        Pad stream with spectrum-matched noise at both ends.

        The front pad matches the first non-flat 5 s of each trace and the
        back pad the last, so neither end of the record has a step in
        amplitude that the model could take for an onset. (A back pad
        matched to the start of the record made spurious P picks in the
        last second of the predictions.)

        Args:
            wf: Input ObsPy stream
            pad_npts: Number of samples to pad at each end
            
        Returns:
            Padded stream
        """
        wf_padded = wf.copy()
        rng = np.random.default_rng(self.seed)

        for trace in wf_padded:
            front_ref = find_reference_signal(trace.data)
            back_ref = find_reference_signal(trace.data[::-1])[::-1]
            front_noise = generate_matching_noise(front_ref, pad_npts, rng=rng)
            back_noise = generate_matching_noise(back_ref, pad_npts, rng=rng)
            trace.data = np.concatenate([front_noise, trace.data, back_noise])
            trace.stats.starttime -= pad_npts * self.dt
        
        return wf_padded
    
    def _infer_batch(self, batch_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fast batch inference wrapper.

        Uses direct model call (faster than model.predict for tight loops) and
        returns float32 numpy arrays.
        """
        if self._compiled_infer is not None:
            pred_result = self._compiled_infer(tf.convert_to_tensor(batch_data))
        else:
            pred_result = self.model(batch_data, training=False)

        if isinstance(pred_result, (list, tuple)) and len(pred_result) == 2:
            predictions, masks = pred_result
        else:
            predictions = pred_result
            masks = None

        if tf.is_tensor(predictions):
            predictions = predictions.numpy()
        else:
            predictions = np.asarray(predictions)
        predictions = predictions.astype(np.float32, copy=False)

        if masks is None:
            masks = np.ones_like(predictions[:, :, 0:1], dtype=np.float32)
        else:
            if tf.is_tensor(masks):
                masks = masks.numpy()
            else:
                masks = np.asarray(masks)
            masks = masks.astype(np.float32, copy=False)

        return predictions, masks

    def _build_window_starts(self, npts: int) -> np.ndarray:
        """
        Build sliding-window starts and ensure tail coverage by appending the
        last possible start when the stride does not land exactly at the end.
        """
        if npts <= self.pred_npts:
            return np.array([0], dtype=np.int64)
        starts = np.arange(
            0, npts - self.pred_npts + 1, self.pred_interval_pt, dtype=np.int64
        )
        last = npts - self.pred_npts
        if starts[-1] != last:
            starts = np.append(starts, last)
        return starts

    def _predict_streaming_accumulate(self, wf: Stream) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        SeisBench-style inference:
        - window view
        - batch infer
        - immediate accumulation

        This avoids materializing full window tensor and full prediction tensor.
        """
        wf_np = np.stack(
            [np.asarray(wf[ch].data, dtype=np.float32) for ch in range(3)],
            axis=-1,
        )
        original_npts = len(wf_np)
        if original_npts <= 0:
            z = np.zeros(0, dtype=np.float32)
            return z.copy(), z.copy(), z.copy()

        if original_npts < self.pred_npts:
            wf_np = np.pad(
                wf_np,
                ((0, self.pred_npts - original_npts), (0, 0)),
                mode="constant",
            )

        total_samples = len(wf_np)
        starts = self._build_window_starts(total_samples)
        n_windows = len(starts)

        P_acc = np.zeros(total_samples, dtype=np.float32)
        S_acc = np.zeros(total_samples, dtype=np.float32)
        M_acc = np.zeros(total_samples, dtype=np.float32)
        W_acc = np.zeros(total_samples, dtype=np.float32)
        local = np.arange(self.pred_npts, dtype=np.int64)
        w = self.position_weights.astype(np.float32, copy=False)

        for b_start in range(0, n_windows, self.batch_size):
            b_end = min(b_start + self.batch_size, n_windows)
            b_starts = starts[b_start:b_end]
            idx = b_starts[:, None] + local[None, :]
            batch_data = wf_np[idx]

            # Match training-time normalization: demean/std per window/channel
            batch_data -= np.mean(batch_data, axis=1, keepdims=True)
            batch_std = np.std(batch_data, axis=1, keepdims=True)
            batch_std[batch_std < 1e-10] = 1.0
            batch_data /= batch_std

            predictions, masks = self._infer_batch(batch_data)

            if self.accumulation_mode == "addat":
                np.add.at(P_acc, idx, predictions[:, :, 0] * w[None, :])
                np.add.at(S_acc, idx, predictions[:, :, 1] * w[None, :])
                np.add.at(M_acc, idx, masks[:, :, 0] * w[None, :])
                np.add.at(W_acc, idx, w[None, :])
            else:
                for i, st in enumerate(b_starts):
                    ed = st + self.pred_npts
                    P_acc[st:ed] += predictions[i, :, 0] * w
                    S_acc[st:ed] += predictions[i, :, 1] * w
                    M_acc[st:ed] += masks[i, :, 0] * w
                    W_acc[st:ed] += w

        W_acc = np.maximum(W_acc, 1e-8)
        out_p = P_acc / W_acc
        out_s = S_acc / W_acc
        out_m = M_acc / W_acc
        return out_p[:original_npts], out_s[:original_npts], out_m[:original_npts]
    
    def _single_entry_predict_batch(
        self,
        wf: Stream,
        start_indices: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run batched direct model inference on fixed-length windows.
        """
        n_win = len(start_indices)
        if n_win == 0:
            empty = np.zeros((0, self.pred_npts), dtype=np.float32)
            return empty, empty, empty

        tr_data = [tr.data.astype(np.float32, copy=False) for tr in wf[:3]]
        npts = len(tr_data[0])
        batch = np.zeros((n_win, self.pred_npts, 3), dtype=np.float32)

        for i, st_idx in enumerate(start_indices):
            win_st = max(0, int(st_idx))
            win_ed = win_st + self.pred_npts
            for ch in range(3):
                seg = tr_data[ch][win_st:min(win_ed, npts)]
                seg_len = len(seg)
                if seg_len > 0:
                    batch[i, :seg_len, ch] = seg

        # Match training-time standardization: demean/std per window per channel.
        batch -= np.mean(batch, axis=1, keepdims=True)
        batch_std = np.std(batch, axis=1, keepdims=True)
        batch_std[batch_std < 1e-10] = 1.0
        batch /= batch_std

        picks, masks = self._infer_batch(batch)

        p_batch = picks[:, :, 0].astype(np.float32, copy=False)
        s_batch = picks[:, :, 1].astype(np.float32, copy=False)
        m_batch = masks[:, :, 0].astype(np.float32, copy=False)
        return p_batch, s_batch, m_batch

    def _detect_events_from_mask(
        self,
        mask: np.ndarray,
        trigger_on: float = 0.30,
        trigger_off: float = 0.30,
        smooth_npts: int = 10,
    ) -> List[Tuple[int, int]]:
        """
        Detect event trigger segments [start, end] from mask probability array.

        The end is the last sample above trigger_off, as obspy's
        trigger_onset gives it.
        """
        m = np.asarray(mask, dtype=np.float32)
        smooth_len = max(1, int(smooth_npts))
        m_s = smooth(m, smooth_len) if smooth_len > 1 else m
        trg = trigger_onset(m_s, trigger_on, trigger_off)
        return [(int(t[0]), int(t[1])) for t in trg]

    def _apply_single_entry_refinement(
        self,
        wf: Stream,
        base_p: np.ndarray,
        base_s: np.ndarray,
        base_m: np.ndarray,
        pre_trigger_sec: float = 5.0,
        trigger_on: float = 0.30,
        trigger_off: float = 0.30,
        smooth_sec: float = 0.10,
        keep_if_refined_mask_lower: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        Detect events from mask and replace P/S/M in each trigger with single-entry output.

        Guard rule:
        If keep_if_refined_mask_lower is True, replacement is skipped when
        mean(refined_mask_segment) < mean(original_mask_segment).

        The single-entry window holds pred_npts samples from pre_trigger_sec
        before the trigger, so only the part of a trigger inside that window
        is replaced; the rest of a longer trigger keeps the sliding-window
        output.
        """
        refined_p = base_p.copy()
        refined_s = base_s.copy()
        refined_m = base_m.copy()

        fs = 1.0 / self.dt
        smooth_npts = max(1, int(round(float(smooth_sec) * fs)))
        events = self._detect_events_from_mask(
            base_m,
            trigger_on=trigger_on,
            trigger_off=trigger_off,
            smooth_npts=smooth_npts,
        )

        event_info = []
        pre_npts = max(0, int(round(float(pre_trigger_sec) * fs)))
        npts = len(base_p)
        replace_jobs = []

        for ev_id, (on_idx, off_idx) in enumerate(events):
            if off_idx <= on_idx:
                continue

            win_start = max(0, on_idx - pre_npts)
            rep_st = max(0, on_idx)
            rep_ed = min(npts, off_idx + 1, win_start + self.pred_npts)
            local_st = rep_st - win_start
            local_ed = local_st + (rep_ed - rep_st)
            if local_ed <= local_st or rep_ed <= rep_st:
                continue
            replace_jobs.append(
                {
                    "event_id": ev_id,
                    "trigger_on_idx": int(on_idx),
                    "trigger_off_idx": int(off_idx),
                    "window_start_idx": int(win_start),
                    "replace_start_idx": int(rep_st),
                    "replace_end_idx": int(rep_ed),
                    "local_start_idx": int(local_st),
                    "local_end_idx": int(local_ed),
                }
            )

        if not replace_jobs:
            return refined_p, refined_s, refined_m, event_info

        # Batched single-entry inference (chunked by self.batch_size for memory safety).
        for b_start in range(0, len(replace_jobs), self.batch_size):
            b_end = min(b_start + self.batch_size, len(replace_jobs))
            jobs = replace_jobs[b_start:b_end]
            start_indices = [j["window_start_idx"] for j in jobs]
            p_batch, s_batch, m_batch = self._single_entry_predict_batch(wf, start_indices)

            for i, j in enumerate(jobs):
                rep_st = j["replace_start_idx"]
                rep_ed = j["replace_end_idx"]
                local_st = j["local_start_idx"]
                local_ed = j["local_end_idx"]
                old_seg_m = base_m[rep_st:rep_ed]
                new_seg_m = m_batch[i, local_st:local_ed]
                old_mean_m = float(np.mean(old_seg_m)) if len(old_seg_m) > 0 else 0.0
                new_mean_m = float(np.mean(new_seg_m)) if len(new_seg_m) > 0 else 0.0

                applied = True
                if keep_if_refined_mask_lower and new_mean_m < old_mean_m:
                    applied = False
                else:
                    refined_p[rep_st:rep_ed] = p_batch[i, local_st:local_ed]
                    refined_s[rep_st:rep_ed] = s_batch[i, local_st:local_ed]
                    refined_m[rep_st:rep_ed] = new_seg_m

                event_info.append(
                    {
                        "event_id": j["event_id"],
                        "trigger_on_idx": j["trigger_on_idx"],
                        "trigger_off_idx": j["trigger_off_idx"],
                        "window_start_idx": j["window_start_idx"],
                        "replace_start_idx": rep_st,
                        "replace_end_idx": rep_ed,
                        "applied": bool(applied),
                        "orig_mean_mask": old_mean_m,
                        "refined_mean_mask": new_mean_m,
                    }
                )

        return refined_p, refined_s, refined_m, event_info

    @staticmethod
    def _fill_non_finite(wf: Stream) -> Stream:
        """
        Set NaN and Inf samples to the mean of the finite samples of their trace.

        A trace with no finite sample is left as it is (predict returns zeros
        for such a record before it gets here). A stream without bad samples
        is returned unchanged; otherwise a copy is changed, not wf.
        """
        bad = [~np.isfinite(tr.data) for tr in wf]
        if not any(b.any() and not b.all() for b in bad):
            return wf
        wf = wf.copy()
        for tr, b in zip(wf, bad):
            if b.any() and not b.all():
                tr.data[b] = tr.data[~b].mean()
        return wf

    def predict(
        self,
        wf: Stream,
        postprocess: bool = False,
        use_single_entry_refined: bool = False,
        pre_trigger_sec: float = 5.0,
        trigger_on: float = 0.30,
        trigger_off: float = 0.30,
        smooth_sec: float = 0.10,
        keep_if_refined_mask_lower: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Main prediction function with proper time alignment.
        
        Strategy:
        - If waveform <= model receptive field: Direct single-window prediction
        - If waveform > model receptive field: 
          1. Pad waveform with spectrum-matched noise (pred_npts at each end,
             each pad matched to its own end of the record; seeded, so repeat
             calls give the same output)
          2. Run sliding window accumulation
          3. Truncate padding from predictions

        NaN and Inf samples are first set to the mean of the finite samples
        of their trace, so that one bad sample does not spoil the windows that
        hold it. A record with a trace that has no finite sample gives zero
        probabilities.

        Args:
            wf: Input waveform stream (3-component)
            postprocess: If True, keep P and S only around detections
                (picks.pred_postprocess, with the keyword arguments in
                self.postprocess_config, or its defaults when that is None)
            use_single_entry_refined: If True, detect triggers from mask and
                replace triggered segments by single-entry inference results.
            pre_trigger_sec: Single-entry window starts this many seconds before trigger-on.
            trigger_on: Trigger-on threshold for mask detection.
            trigger_off: Trigger-off threshold for mask detection.
            smooth_sec: Smoothing duration (seconds) before triggering.
            keep_if_refined_mask_lower: If True, keep original segment when
                refined segment has lower mean mask probability.
            
        Returns:
            Tuple of (P_predictions, S_predictions, Mask_predictions)
        """
        original_npts = len(wf[0].data)
        if any(len(tr.data) and not np.isfinite(tr.data).any() for tr in wf):
            zeros = np.zeros(original_npts, dtype=np.float32)
            return zeros, zeros.copy(), zeros.copy()
        wf = self._fill_non_finite(wf)

        # Case 1: Short waveform - direct prediction (no sliding window)
        # Use direct prediction if waveform fits within model receptive field
        if original_npts <= self.pred_npts:
            logger.debug(f"Short waveform ({original_npts} samples): using direct prediction")

            # Simply pad with zeros at the end to reach model input size
            _wf = wf.copy()
            for tr in _wf:
                data = tr.data.astype(np.float32)
                if len(data) < self.pred_npts:
                    # Pad with zeros at the end
                    data = np.pad(data, (0, self.pred_npts - len(data)), mode='constant', constant_values=0)
                else:
                    # Cut a component longer than the first to one window
                    data = data[:self.pred_npts]
                tr.data = data

            _wf = stream_standardize(_wf, data_length=self.pred_npts)

            # Single prediction
            batch_data = np.stack([W.data for W in _wf], axis=-1)[np.newaxis, ...]
            picks, masks = self._infer_batch(batch_data)

            # Extract predictions - truncate to match original length
            array_P = picks[0, :original_npts, 0]
            array_S = picks[0, :original_npts, 1]
            array_M = masks[0, :original_npts, 0]

            del batch_data, picks, masks, _wf
        
        # Case 2: Long waveform - sliding window with noise padding
        else:
            logger.debug(f"Long waveform ({original_npts} samples): using sliding window")
            
            # Pad with spectrum-matched noise at both ends
            pad_npts = self.pred_npts
            wf_padded = self._pad_stream_with_noise(wf, pad_npts)
            padded_len = len(wf_padded[0].data)
            
            logger.debug(f"Padded: {original_npts} -> {padded_len} samples (pad={pad_npts})")
            
            # Streaming inference and accumulation (lower memory, less Python overhead).
            P_padded, S_padded, M_padded = self._predict_streaming_accumulate(wf_padded)

            del wf_padded
            
            # Truncate padding: keep only [pad_npts : pad_npts + original_npts]
            array_P = P_padded[pad_npts:pad_npts + original_npts]
            array_S = S_padded[pad_npts:pad_npts + original_npts]
            array_M = M_padded[pad_npts:pad_npts + original_npts]
            
            del P_padded, S_padded, M_padded
        
        # Zero any sample where P, S, or M is NaN/Inf so find_peaks /
        # trigger_onset downstream never see invalid floats.
        invalid_mask = (
            np.isnan(array_P) | np.isinf(array_P)
            | np.isnan(array_S) | np.isinf(array_S)
            | np.isnan(array_M) | np.isinf(array_M)
        )
        array_P[invalid_mask] = 0.0
        array_S[invalid_mask] = 0.0
        array_M[invalid_mask] = 0.0

        if use_single_entry_refined:
            array_P, array_S, array_M, _ = self._apply_single_entry_refinement(
                wf=wf,
                base_p=array_P,
                base_s=array_S,
                base_m=array_M,
                pre_trigger_sec=pre_trigger_sec,
                trigger_on=trigger_on,
                trigger_off=trigger_off,
                smooth_sec=smooth_sec,
                keep_if_refined_mask_lower=keep_if_refined_mask_lower,
            )
        
        # Apply postprocessing if requested
        if postprocess:
            array_P, array_S, array_M = pred_postprocess(
                array_P, array_S, array_M,
                dt=self.dt,
                **(self.postprocess_config or {}),
            )
        
        return array_P, array_S, array_M
    
    def annotate_stream(
        self,
        wf: Stream,
        postprocess: bool = False,
        use_single_entry_refined: bool = False,
        pre_trigger_sec: float = 5.0,
        trigger_on: float = 0.30,
        trigger_off: float = 0.30,
        smooth_sec: float = 0.10,
        keep_if_refined_mask_lower: bool = True,
    ) -> Tuple[Stream, Stream, Stream]:
        """
        Annotate stream with REDPAN predictions, creating ObsPy streams.
        
        Args:
            wf: Input ObsPy stream (3-component seismic data)
            postprocess: Whether to apply postprocessing
            use_single_entry_refined: If True, apply single-entry refinement.
            
        Returns:
            Tuple of (P_stream, S_stream, M_stream) as ObsPy Stream objects
        """
        # Get predictions
        array_P, array_S, array_M = self.predict(
            wf,
            postprocess=postprocess,
            use_single_entry_refined=use_single_entry_refined,
            pre_trigger_sec=pre_trigger_sec,
            trigger_on=trigger_on,
            trigger_off=trigger_off,
            smooth_sec=smooth_sec,
            keep_if_refined_mask_lower=keep_if_refined_mask_lower,
        )
        
        # Create output streams
        P_stream, S_stream, M_stream = Stream(), Stream(), Stream()
        
        W_data = [array_P, array_S, array_M]
        W_chn = ["redpan_P", "redpan_S", "redpan_mask"]
        W_sac = [P_stream, S_stream, M_stream]
        
        for k in range(3):
            W = deepcopy(wf[0])
            W.data = W_data[k]
            W.stats.channel = W_chn[k]
            W_sac[k].append(W)
        
        # Slice to match original time window (safety check)
        P_stream = P_stream.slice(wf[0].stats.starttime, wf[0].stats.endtime)
        S_stream = S_stream.slice(wf[0].stats.starttime, wf[0].stats.endtime)
        M_stream = M_stream.slice(wf[0].stats.starttime, wf[0].stats.endtime)
        
        del wf, array_P, array_S, array_M, W_data, W_sac
        
        logger.debug(f"Created annotated streams: P={len(P_stream[0].data)}, "
                    f"S={len(S_stream[0].data)}, M={len(M_stream[0].data)} samples")
        
        return P_stream, S_stream, M_stream
