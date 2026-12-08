"""Fig02_SNR: label SNR of the released P and S labels that keep the analyst time and of those with a RED-PAN time.

Inputs:  the earthquake metadata of the release (trace_{p,s}_snr_db, trace_{p,s}_status)
Output:  outputs/paper/Fig02_SNR.{png,pdf}

trace_p_snr_db and trace_s_snr_db give the SNR of each label on the released trace in dB (rose.qc.label_snr_db):
mean removed, 1 Hz Butterworth high-pass of order four in one forward pass, root mean square amplitude of the 5 s
from the label over that of the 5 s before it, largest value of the components, 20 log10. The two sources are
stacked, so the top of the stack counts all labels with a value. The medians in the inset use every label with a
value, also those outside the drawn range, and the script prints how many values the axis leaves out.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import metadata_files, savefig

C_MANUAL, C_REPICK = "#2f6f9f", "#e07b39"
LO, HI = -10.0, 80.0


def labels():
    cols = ["trace_p_snr_db", "trace_s_snr_db", "trace_p_status", "trace_s_status",
            "trace_p_arrival_time", "trace_s_arrival_time"]
    return pd.concat([pd.read_csv(f, usecols=cols, low_memory=False) for f in metadata_files()], ignore_index=True)


def build_figure(md):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    _panel(axes[0], md, "p", "(a) P labels")
    _panel(axes[1], md, "s", "(b) S labels")
    fig.tight_layout()
    return fig


def _panel(ax, md, ph, title):
    v = md[f"trace_{ph}_snr_db"].to_numpy(float)
    src = md[f"trace_{ph}_status"].to_numpy()
    has_label = md[f"trace_{ph}_arrival_time"].notna().to_numpy()
    ok = np.isfinite(v)
    bins = np.arange(LO, HI + 0.5, 1.0)
    manual = v[ok & (src == "manual")]
    repick = v[ok & (src == "repick")]
    counts, _, _ = ax.hist([manual, repick], bins=bins, stacked=True, color=[C_MANUAL, C_REPICK],
                           edgecolor="white", linewidth=0.3, label=["Analyst time", "RED-PAN time"])
    ax.set_ylim(0, 1.25 * float(np.max(counts)))
    ax.set_xlim(LO, HI)
    ax.set_xlabel("Label SNR (dB)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Labels per 1 dB bin", fontsize=12, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}".replace("-", "−")))
    ax.text(-0.12, 1.04, title, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")
    ax.legend(fontsize=9.5, framealpha=0.9, loc="upper right", borderpad=0.4)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    med_m, med_r, med_a = np.median(manual), np.median(repick), np.median(v[ok])
    text = (f"median label SNR\n"
            f"  analyst time  {med_m:.1f} dB\n"
            f"  all labels    {med_a:.1f} dB")
    ax.text(0.97, 0.70, text, transform=ax.transAxes, fontsize=9, va="top", ha="right", multialignment="left", family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.92, edgecolor="0.4"))
    q = np.percentile(v[ok], [5, 95])
    print(f"{title}: labels {int(has_label.sum())}, with a value {int(ok.sum())} (analyst {manual.size}, RED-PAN "
          f"{repick.size}), without a value {int((has_label & ~ok).sum())}; median analyst {med_m:.2f}, RED-PAN "
          f"{med_r:.2f}, all {med_a:.2f} dB; 5th and 95th percentiles {q[0]:.1f} and {q[1]:.1f} dB; "
          f"below {LO:.0f} dB {int((v[ok] < LO).sum())}, above {HI:.0f} dB {int((v[ok] > HI).sum())}, "
          f"below 0 dB {int((v[ok] < 0).sum())}, above 40 dB {int((v[ok] > 40).sum())}, "
          f"above 60 dB {int((v[ok] > 60).sum())}; analyst share below 0 dB "
          f"{100 * (manual < 0).mean():.2f} %, RED-PAN share below 0 dB {100 * (repick < 0).mean():.2f} %")


if __name__ == "__main__":
    md = labels()
    fig = build_figure(md)
    savefig(fig, "Fig02_SNR")
    plt.close(fig)
