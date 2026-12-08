"""Fig03_Pick_stat: instrument band, distance against travel time, epicentral
distance of the event and stream pairs, and the back azimuth rose.

Inputs:  the event table and pick table of the release
Output:  outputs/paper/Fig03_Pick_stat.{png,pdf}

Panels (a), (c) and (d) count event and stream pairs, not picks. A pair is
one event and one `station_id` (network, station, location and band). The
station code comes from `station_id`. The back
azimuth is the direction measured at the station toward the event, which is
how the picks table and the released `path_back_azimuth_deg` store it. The
rose draws bar length proportional to the square root of the count, so the
area of each wedge is proportional to the count.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import CATALOG_CSV, PICKS_CSV, savefig

# P and S colours, the same in Figs. 4 and 6 of the paper. The pair stays distinct for colour-blind readers.
C_P, C_S = "#2f6f9f", "#c0504d"
C_ONE = "#5b7f9c"


def build_figure():
    catalog = pd.read_csv(CATALOG_CSV, usecols=["event_index", "time"])
    catalog["time"] = pd.to_datetime(catalog["time"], errors="coerce")

    picks = pd.read_csv(PICKS_CSV)
    picks["final_arrival"] = pd.to_datetime(picks.final_arrival, errors="coerce")
    picks = picks.merge(catalog.rename(columns={"time": "evot"}),
                        on="event_index", how="left")
    picks["arrival_sec"] = (picks.final_arrival - picks.evot).dt.total_seconds()
    picks["channel"] = picks.station_id.str.split(".").str[-1]

    pairs = picks.drop_duplicates(subset=["event_index", "station_id"])
    epi = pairs.epi_dist.to_numpy(float)
    baz = pairs.back_azimuth.to_numpy(float)
    channel_counts = pairs["channel"].value_counts()
    finite = np.isfinite(baz)
    quadrant = np.floor((baz[finite] % 360) / 90).astype(int)
    bin10 = np.floor((baz[finite] % 360) / 10).astype(int)
    print("pairs:", len(pairs), "epicentral median:", round(float(np.nanmedian(epi)), 1),
          "max:", round(float(np.nanmax(epi)), 1),
          "hypocentral max:", round(float(np.nanmax(pairs.hyp_dist)), 1),
          "pairs beyond 500 km:", int((epi > 500).sum()),
          "beyond 200 km:", int((epi > 200).sum()),
          f"({100 * (epi > 200).mean():.1f} %)")
    qc = np.bincount(quadrant, minlength=4)
    bc = np.bincount(bin10, minlength=36)
    print("pairs without a back azimuth:", int((~finite).sum()),
          "back azimuth per quadrant:", qc.min(), "to", qc.max(),
          "per 10 deg bin:", bc.min(), "to", bc.max())
    print("stream pairs by band:", channel_counts.to_dict())

    fig = plt.figure(figsize=(8.5, 8.5))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.4,
                          left=0.08, right=0.96, top=0.94, bottom=0.08)

    # (a) one neutral colour: the axis already names the categories
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(channel_counts.index, channel_counts.values, width=0.55,
                   color=C_ONE, edgecolor="white", linewidth=0.8)
    ax1.set_yscale("log")
    ax1.set_ylim(1, channel_counts.max() * 4)
    for b, n in zip(bars, channel_counts.values):
        ax1.text(b.get_x() + b.get_width() / 2, n * 1.25, f"{n:,}",
                 ha="center", va="bottom", fontsize=9)
    _label_panel(ax1, "Channel code", "Event and stream pairs",
                 "(a) Channel code")
    ax1.set_yticks([1, 10, 100, 1000, 10000, 100000])
    ax1.set_yticklabels(["1", "10", "100", "1,000", "10,000", "100,000"])

    # (b) P and S travel time branches
    ax2 = fig.add_subplot(gs[0, 1])
    picks_p = picks[picks.phase_hint == "p"]
    picks_s = picks[picks.phase_hint == "s"]
    ax2.scatter(picks_p.hyp_dist, picks_p.arrival_sec, s=1, alpha=0.35,
                c=C_P, label="P", edgecolors="none", rasterized=True)
    ax2.scatter(picks_s.hyp_dist, picks_s.arrival_sec, s=1, alpha=0.35,
                c=C_S, label="S", edgecolors="none", rasterized=True)
    ax2.set_xlim(0, 1350)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    # all picks inside the axis: P picks before the released origin time (down to -1.83 s) and S to 200.9 s
    ax2.set_ylim(-5, 210)
    _label_panel(ax2, "Hypocentral distance (km)", "Travel time (s)",
                 "(b) Travel time")
    leg = ax2.legend(loc="upper left", fontsize=11, frameon=True,
                     markerscale=4, handletextpad=0.5)
    for lh in leg.legend_handles:
        lh.set_alpha(1)

    # (c) every pair, out to the farthest station, on a log count axis
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(epi, bins=np.arange(0, 1350, 25), color=C_ONE,
             edgecolor="white", linewidth=0.5)
    ax3.set_yscale("log")
    ax3.set_xlim(0, 1325)
    ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    _label_panel(ax3, "Epicentral distance (km)", "Event and stream pairs",
                 "(c) Epicentral distance")
    ax3.set_yticks([1, 10, 100, 1000, 10000])
    ax3.set_yticklabels(["1", "10", "100", "1,000", "10,000"])

    # (d) back azimuth, station toward event, wedge area proportional to count
    ax4 = fig.add_subplot(gs[1, 1], projection="polar")
    nbins = 36
    edges = np.linspace(0, 2 * np.pi, nbins + 1)
    hist, _ = np.histogram(np.deg2rad(baz[np.isfinite(baz)] % 360), bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    ax4.bar(centers, np.sqrt(hist), width=2 * np.pi / nbins, color=C_ONE,
            edgecolor="white", linewidth=0.6)
    ax4.set_theta_zero_location("N")
    ax4.set_theta_direction(-1)
    ax4.text(-0.12, 1.09, "(d) Back azimuth", transform=ax4.transAxes,
             fontsize=14, fontweight="bold", va="bottom", ha="left")
    ax4.set_xticks(np.deg2rad([0, 90, 180, 270]))
    ax4.set_xticklabels(["N", "E", "S", "W"], fontsize=10)
    rticks = [2000, 5000, 10000]
    ax4.set_yticks(np.sqrt(rticks))
    ax4.set_yticklabels([f"{t:,}" for t in rticks], fontsize=8)
    ax4.set_rlabel_position(22.5)
    ax4.grid(True, linestyle="--", alpha=0.4, linewidth=0.8)
    ax4.text(0.5, -0.12, "pairs per 10° wedge, wedge area proportional to count",
             transform=ax4.transAxes, fontsize=9, ha="center", va="top")

    fig.tight_layout()
    return fig


def _label_panel(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=13, fontweight="bold")
    ax.text(-0.12, 1.07, title, transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="bottom", ha="left")
    ax.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.8)
    ax.tick_params(axis="both", which="major", labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


if __name__ == "__main__":
    fig = build_figure()
    savefig(fig, "Fig03_Pick_stat")
    plt.close(fig)
