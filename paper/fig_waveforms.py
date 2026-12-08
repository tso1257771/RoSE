"""Waveform examples of the four label categories (Fig_waveforms).

One trace of each category is drawn at random (numpy default_rng, seed 1) from all released earthquake traces that
meet the category rule and have both labels inside the trace:
  (a) P and S keep the analyst time (trace_p_status and trace_s_status manual);
  (b) the P label is a RED-PAN time (trace_p_repick_method redpan) that replaced an analyst time more than 0.5 s away;
  (c) the P label is the time of the AIC minimum (trace_p_repick_method aic);
  (d) the S label is a RED-PAN time and the trace has no analyst S time.
Waveforms: mean removed, 1 to 45 Hz zero phase Butterworth bandpass of order four (the benchmark filter), each
component scaled by its largest absolute value in the panel. Left: the whole trace; right: 4 s around the label of
the category. Prints the number of candidate traces and the chosen trace of each category.
"""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.signal import butter, sosfiltfilt

from _common import ROSE_DIR, ensure_fig_dir, metadata_files

plt.rcParams["font.size"] = 8
C_MANUAL, C_REPICK = "#2f6f9f", "#e07b39"  # the colours of the analyst and RED-PAN labels in fig02_snr.py

COLS = ["trace_name", "trace_chunk", "source_id", "station_network_code", "station_code", "station_channel",
        "trace_start_time", "trace_p_arrival_time", "trace_s_arrival_time", "trace_p_manual_time",
        "trace_s_manual_time", "trace_p_status", "trace_s_status", "trace_p_repick_method", "trace_p_in_window",
        "trace_s_in_window", "path_ep_distance_km", "source_depth_km", "source_magnitude", "source_magnitude_type"]
md = pd.concat([pd.read_csv(f, usecols=COLS, dtype={"trace_chunk": str}, low_memory=False)
                for f in metadata_files()], ignore_index=True)
for c in ["trace_start_time", "trace_p_arrival_time", "trace_s_arrival_time", "trace_p_manual_time",
          "trace_s_manual_time"]:
    md[c] = pd.to_datetime(md[c], format="ISO8601", utc=True)
both_in = (md.trace_p_in_window.astype(str) == "True") & (md.trace_s_in_window.astype(str) == "True")
dp = (md.trace_p_arrival_time - md.trace_p_manual_time).dt.total_seconds()
cats = {
    "a": both_in & (md.trace_p_status == "manual") & (md.trace_s_status == "manual"),
    "b": both_in & (md.trace_p_repick_method == "redpan") & md.trace_p_manual_time.notna() & (dp.abs() > 0.5),
    "c": both_in & (md.trace_p_repick_method == "aic"),
    "d": both_in & (md.trace_s_status == "repick") & md.trace_s_manual_time.isna(),
}
rng = np.random.default_rng(1)
pick = {}
for k, m in cats.items():
    idx = np.flatnonzero(m.values)
    pick[k] = md.iloc[int(rng.choice(idx))]
    r = pick[k]
    print(f"({k}) {int(m.sum()):,} candidate traces; chosen {r.source_id} {r.station_network_code}.{r.station_code} "
          f"{r.station_channel}, epicentral distance {r.path_ep_distance_km:.1f} km, depth {r.source_depth_km:.1f} km, "
          f"{r.source_magnitude_type} {r.source_magnitude}")

SOS = butter(4, [1.0, 45.0], btype="bandpass", fs=100.0, output="sos")


def load(r):
    """The three components of the trace, mean removed and bandpass filtered."""
    bucket, rest = r.trace_name.split("$")
    row = int(rest.split(",")[0])
    n = int(rest.split(":")[-1])
    with h5py.File(ROSE_DIR / f"waveforms{r.trace_chunk}.hdf5", "r") as h:
        x = h[f"data/{bucket}"][row, :3, :n].astype(float)
    x = x - x.mean(axis=1, keepdims=True)
    return sosfiltfilt(SOS, x, axis=1)


ROWS = [("a", "P", "(a) Analyst P and S"), ("b", "P", "(b) RED-PAN P replaced analyst P"),
        ("c", "P", "(c) AIC P time"), ("d", "S", "(d) RED-PAN S added")]
fig, axes = plt.subplots(4, 2, figsize=(7.0, 6.0),
                         gridspec_kw={"width_ratios": [2.3, 1], "hspace": 0.62, "wspace": 0.08})
for i, (k, ph, title) in enumerate(ROWS):
    r = pick[k]
    x = load(r)
    t = np.arange(x.shape[1]) / 100.0

    def rel(ts, r=r):
        return (ts - r.trace_start_time).total_seconds()

    lab = {"P": rel(r.trace_p_arrival_time), "S": rel(r.trace_s_arrival_time)}
    man = {"P": rel(r.trace_p_manual_time) if pd.notna(r.trace_p_manual_time) else None,
           "S": rel(r.trace_s_manual_time) if pd.notna(r.trace_s_manual_time) else None}
    stat = {"P": r.trace_p_status, "S": r.trace_s_status}
    focus = lab[ph]
    for j, ax in enumerate(axes[i]):
        sel = np.ones_like(t, bool) if j == 0 else (t >= focus - 2.0) & (t <= focus + 2.0)
        for c in range(3):
            y = x[c, sel]
            y = y / (np.abs(y).max() or 1.0)
            ax.plot(t[sel], y * 0.45 - c, color="0.15", lw=0.4 if j == 0 else 0.6)
        for q in "PS":
            if man[q] is not None:
                ax.axvline(man[q], color=C_MANUAL, lw=1.0, ls="--" if stat[q] == "repick" else "-", zorder=3)
            if stat[q] == "repick":
                ax.axvline(lab[q], color=C_REPICK, lw=1.0, zorder=4)
        ax.set_yticks([0, -1, -2])
        ax.set_yticklabels(["Z", "N", "E"] if j == 0 else [])
        ax.set_ylim(-2.6, 0.6)
        if j == 0:
            ax.set_xlim(0, t[-1])
            ax.set_title(title, loc="left", fontsize=8)
        else:
            ax.set_xlim(focus - 2.0, focus + 2.0)
        if i == 3:
            ax.set_xlabel("Time after trace start (s)")

h = [Line2D([], [], color=C_MANUAL, lw=1.0), Line2D([], [], color=C_MANUAL, lw=1.0, ls="--"),
     Line2D([], [], color=C_REPICK, lw=1.0)]
fig.legend(h, ["Analyst time (label)", "Analyst time (replaced)", "RED-PAN time (label)"], loc="lower center",
           ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.13)
out = ensure_fig_dir()
for ext in ("pdf", "png"):
    fig.savefig(out / f"Fig_waveforms.{ext}", dpi=300)
print("Saved: Fig_waveforms.png / Fig_waveforms.pdf")
for k, ph, _ in ROWS:
    r = pick[k]
    d = (r.trace_p_arrival_time - r.trace_p_manual_time).total_seconds() if pd.notna(r.trace_p_manual_time) else None
    print(f"({k}) P label minus analyst P: {d if d is None else round(d, 3)} s")
