"""Fig04_Catalog_stat: ROMPLUS magnitude, annual, depth, and gap distributions.

Input:   the event table of the release
Output:  outputs/paper/Fig04_Catalog_stat.{png,pdf}
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import CATALOG_CSV, savefig

C_ML, C_MW = "#1b7837", "#762a83"
C_ONE = "#8c8c8c"


def _spruce(ax):
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.8)
    ax.tick_params(axis="both", which="major", labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def build_figure():
    catalog = pd.read_csv(CATALOG_CSV)
    catalog["time"] = pd.to_datetime(catalog["time"], errors="coerce")
    catalog["year"] = catalog["time"].dt.year
    catalog["depth"] = pd.to_numeric(catalog["depth"], errors="coerce")
    catalog["gap"] = pd.to_numeric(catalog["gap"], errors="coerce")

    ml_vals = pd.to_numeric(catalog["ML_ROMPLUS"], errors="coerce").dropna().values
    mw_vals = pd.to_numeric(catalog["Mw_ROMPLUS"], errors="coerce").dropna().values
    mag_lo = np.floor(min(ml_vals.min(), mw_vals.min()) * 10) / 10
    mag_hi = np.ceil(max(ml_vals.max(), mw_vals.max()) * 10) / 10
    # ROMPLUS gives magnitudes in steps of 0.1. Bins centered on those steps keep
    # floating point rounding from moving values into the neighbouring bin.
    mag_bins = np.round(np.arange(mag_lo - 0.05, mag_hi + 0.1, 0.1), 2)
    ml_counts, _ = np.histogram(ml_vals, bins=mag_bins)
    mw_counts, _ = np.histogram(mw_vals, bins=mag_bins)

    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.4,
                          left=0.08, right=0.96, top=0.95, bottom=0.08)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]

    ax = axes[0]
    ax.stairs(ml_counts, mag_bins, color=C_ML, lw=2.0, baseline=None,
              label=fr"ROMPLUS $M_L$ ({len(ml_vals):,} events)")
    ax.stairs(mw_counts, mag_bins, color=C_MW, lw=2.0, ls="--", baseline=None,
              label=fr"ROMPLUS $M_w$ ({len(mw_vals):,} events)")
    ax.set_xlabel("Magnitude", fontsize=13, fontweight="bold")
    ax.set_ylabel("Events per 0.1 magnitude bin", fontsize=13, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 30000)
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.text(-0.12, 1.05, "(a) ROMPLUS magnitude distribution",
            transform=ax.transAxes, fontsize=14, fontweight="bold",
            va="bottom", ha="left")
    ax.legend(loc="upper right", fontsize=11, frameon=True, framealpha=0.95)
    _spruce(ax)

    ax = axes[1]
    year_counts = catalog["year"].dropna().value_counts().sort_index()
    ax.bar(year_counts.index.values, year_counts.values, width=0.6,
           edgecolor="white", color=C_ONE, linewidth=0.8)
    ax.set_xlabel("Year", fontsize=13, fontweight="bold")
    ax.set_ylabel("Events", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xticks(year_counts.index.values)
    ax.set_xticklabels(year_counts.index.astype(int), rotation=45, ha="right",
                       fontsize=11)
    ax.text(-0.12, 1.05, "(b) Events per year", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="bottom", ha="left")
    _spruce(ax)

    ax = axes[2]
    depth = catalog["depth"].dropna()
    ax.hist(depth, bins=np.arange(0, 204, 4), color=C_ONE,
            edgecolor="white", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.7, 20000)
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.axvline(60, color="0.25", lw=1.2, ls="--")
    ax.annotate("60 km", (60, 8000), xytext=(5, 0),
                textcoords="offset points", fontsize=11, color="0.25")
    ax.set_xlim(0, 200)
    ax.set_xlabel("Depth (km)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Events per 4 km bin", fontsize=13, fontweight="bold")
    ax.text(-0.12, 1.05, "(c) Depth distribution", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="bottom", ha="left")
    _spruce(ax)

    ax = axes[3]
    ax.hist(catalog["gap"].dropna(), bins=np.arange(0, 370, 10), color=C_ONE,
            edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Azimuthal gap (°)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Events per 10° bin", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.text(-0.12, 1.05, "(d) Azimuthal gap distribution",
            transform=ax.transAxes, fontsize=14, fontweight="bold",
            va="bottom", ha="left")
    _spruce(ax)

    deep = depth[depth >= 60]
    print("depth: deep n", len(deep), "median", round(deep.median(), 1),
          "max", round(depth.max(), 2), ">150", int((depth > 150).sum()),
          ">180", int((depth > 180).sum()))
    return fig


if __name__ == "__main__":
    fig = build_figure()
    savefig(fig, "Fig04_Catalog_stat")
    plt.close(fig)
