"""Pick extraction + post-processing helpers used by `core.REDPAN`.

Vendored (minimal subset) from https://github.com/tso1257771/RED-PAN
under its MIT license; relicensed under the RoSE repo's MIT LICENSE.
"""
import numpy as np
from copy import deepcopy
from scipy.signal import find_peaks
from obspy.signal.trigger import trigger_onset


def picker_info(
    tar_mask,
    tar_p,
    tar_s,
    args=None,
):
    """ 
    Performs detection and picking on predicted data.
    Parameters
    ----------
    mask : 1D array
        Detection probabilities. 
        
    tar_p : 1D array
        P arrival probabilities.  
        
    tar_s : 1D array
        S arrival probabilities. 

    args : dic
        A dictionary containing all of the input parameters.  
    Returns
    -------    
    matches : dic
        Contains the information for the detected and picked event.            
        
    matches : dic
        {detection start-time:
        [ detection end-time, detection probability, 
        P arrival, P probabiliy, 
        S arrival,  S probability]}
    """
    if args is None:
        args = {"detection_threshold": 0.3,
                "P_threshold": 0.1, "S_threshold": 0.1}
    p_peaks = find_peaks(tar_p, height=args["P_threshold"], distance=100)[0]
    s_peaks = find_peaks(tar_s, height=args["S_threshold"], distance=100)[0]
    eq_detects = trigger_onset(
        tar_mask, args["detection_threshold"], args["detection_threshold"]
    )

    if len(eq_detects) == 0:
        return {}

    eq_detects = eq_detects[
        np.delete(
            np.arange(len(eq_detects)),
            np.where((eq_detects[:, 1] - eq_detects[:, 0] < 50))[0],
        )
    ]

    eq_collections = {}
    for e in range(len(eq_detects)):
        try:
            potential_P = p_peaks[
                np.array(
                    [
                        p in np.arange(eq_detects[e][0] - 100, eq_detects[e][1] + 100)
                        for p in p_peaks
                    ]
                )
            ]
            potential_S = s_peaks[
                np.array(
                    [
                        s in np.arange(eq_detects[e][0] - 100, eq_detects[e][1] + 100)
                        for s in s_peaks
                    ]
                )
            ]

            P_peak_idx = np.argmax(tar_p[potential_P])
            S_peak_idx = np.argmax(tar_s[potential_S])

            eq_collections[eq_detects[e][0]] = [
                # eq mask info
                eq_detects[e][1],
                np.mean(tar_mask[eq_detects[e][0] : eq_detects[e][1]]),
                # p peak info
                potential_P[P_peak_idx],
                tar_p[potential_P[P_peak_idx]],
                # s peak info
                potential_S[S_peak_idx],
                tar_s[potential_S[S_peak_idx]],
            ]
        except (IndexError, ValueError):
            # argmax on an empty potential_P / potential_S — no peak fell
            # in this trigger window.
            continue
    return eq_collections


def pred_postprocess(
    array_P_med,
    array_S_med,
    array_M_med,
    dt=0.01,
    mask_err_win=0.5,
    detection_threshold=0.3,
    P_threshold=0.1,
    S_threshold=0.1
):
    """Predictions postprocessing
    1. filter the prediction functions using detection mask
    2. zero-padding non-detected space

    The mask is kept inside each detection of picker_info, and P and S
    within mask_err_win seconds of it, cut at the ends of the record.
    """

    pick_args = {
        "detection_threshold": detection_threshold, 
        "P_threshold": P_threshold,
        "S_threshold": S_threshold
    }

    n_len = len(array_P_med)
    err_win = int(mask_err_win / dt)

    matches = picker_info(array_M_med, array_P_med, array_S_med, pick_args)

    r_funM, r_funP, r_funS = np.zeros(n_len), np.zeros(n_len), np.zeros(n_len)

    for K in matches.items():
        detect_st_pt = K[0]
        detect_ed_pt = K[1][0]
        # A negative start would count from the end of the record.
        win_st = max(0, detect_st_pt - err_win)
        win_ed = detect_ed_pt + err_win

        # trigger_onset gives the last sample of the detection, so it is kept too.
        r_funM[detect_st_pt:detect_ed_pt + 1] = \
            deepcopy(array_M_med[detect_st_pt:detect_ed_pt + 1])
        r_funP[win_st:win_ed] = deepcopy(array_P_med[win_st:win_ed])
        r_funS[win_st:win_ed] = deepcopy(array_S_med[win_st:win_ed])

    return r_funP, r_funS, r_funM
