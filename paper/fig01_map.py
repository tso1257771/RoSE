"""Fig01_Map: station distribution, map of seismicity, and 3D view.

Inputs:  station positions of the release metadata (_common.stations), the relocated
         event table and pick table of the release
Output:  outputs/paper/Fig01_Map.{png,pdf}
"""
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from matplotlib.colors import Normalize

from _common import (CATALOG_CSV, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN,
                     PICKS_CSV, savefig, stations as load_stations)

# The figure is 33 cm wide and is printed at about 17 cm, so these sizes print
# at about 7 to 9 pt.
FS_TICK, FS_LABEL, FS_TITLE = 14, 16, 17


def build_figure():
    stations = load_stations()
    catalog = pd.read_csv(CATALOG_CSV).sort_values("depth").reset_index(drop=True)
    # Station codes from station_id (network.station.location.band).
    picks = pd.read_csv(PICKS_CSV, usecols=["station_id"])
    codes = picks.station_id.str.split(".").str[1].unique()
    sel_stations = stations[stations.station.isin(codes)]
    map_stations = sel_stations[
        sel_stations.longitude.between(LON_MIN, LON_MAX)
        & sel_stations.latitude.between(LAT_MIN, LAT_MAX)
    ]

    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.2], height_ratios=[0.95, 0.95],
                          hspace=0.35, wspace=0.12, left=0.06, right=0.98,
                          top=0.94, bottom=0.08)
    gs2 = fig.add_gridspec(4, 2, width_ratios=[1, 1.2],
                           height_ratios=[0.95, 0.95, 0.08, 0.08],
                           hspace=0.35, wspace=0.12, left=0.06, right=0.92,
                           top=0.94, bottom=0.10)

    ax_stations = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax_catalog = fig.add_subplot(gs[1, 0], projection=ccrs.PlateCarree())
    ax_3d = fig.add_subplot(gs2[0:3, 1], projection="3d")
    cax = fig.add_subplot(gs2[3, 1])

    _draw_map_base(ax_stations)
    ax_stations.scatter(map_stations.longitude, map_stations.latitude,
                        c="blue", s=30, marker="^", edgecolors="black",
                        linewidths=0.5, transform=ccrs.PlateCarree(),
                        zorder=3, label="Stations", alpha=0.9)
    # The count goes in the title: a legend or count box inside the map covered stations.
    ax_stations.set_title(f"(a) Stations (n = {len(map_stations)})", fontsize=FS_TITLE,
                          fontweight="bold", pad=10)

    _draw_map_base(ax_catalog)
    ax_catalog.scatter(catalog.longitude, catalog.latitude,
                       c=catalog.depth, s=1, vmax=200, cmap="viridis",
                       alpha=0.5, transform=ccrs.PlateCarree(), zorder=3,
                       rasterized=True)
    ax_catalog.set_title(f"(b) Epicenters (n = {len(catalog):,})", fontsize=FS_TITLE,
                         fontweight="bold", pad=10)

    catalog_clean = catalog.dropna(subset=["longitude", "latitude", "depth"])
    mag_data = pd.to_numeric(catalog_clean["Mw_ROMPLUS"], errors="coerce")
    # Symbol area in points^2 = MW_SIZE * Mw^2, for the scatter and the size key alike. The figure prints at about
    # half its size, so 0.5 (the earlier factor) gave symbols too small to tell apart in the key.
    MW_SIZE = 4.0
    sizes = (mag_data.fillna(mag_data.min()) ** 2) * MW_SIZE
    n_nomag = int(mag_data.isna().sum())
    print(f"Fig1c: {n_nomag} events without a ROMPLUS Mw drawn at the minimum size")
    ax_3d.scatter(catalog_clean.longitude, catalog_clean.latitude,
                  -catalog_clean.depth, c=catalog_clean.depth, s=sizes,
                  cmap="viridis", marker="o", edgecolors="black", linewidths=0.3,
                  alpha=0.6, vmin=0, vmax=200, rasterized=True)
    ax_3d.set_xlabel("Longitude (° E)", fontsize=FS_LABEL, fontweight="bold", labelpad=18)
    ax_3d.set_ylabel("Latitude (° N)", fontsize=FS_LABEL, fontweight="bold", labelpad=18)
    ax_3d.set_zlabel("Depth (km)", fontsize=FS_LABEL, fontweight="bold", labelpad=12)
    ax_3d.tick_params(labelsize=FS_TICK)
    ax_3d.set_title("(c) 3D seismicity distribution", fontsize=FS_TITLE,
                    fontweight="bold", pad=15)
    ax_3d.set_xlim(LON_MIN, LON_MAX)
    ax_3d.set_ylim(LAT_MIN, LAT_MAX)
    ax_3d.set_zlim(-200, 0)
    ax_3d.set_zticks([-200, -150, -100, -50, 0])
    ax_3d.set_zticklabels(["200", "150", "100", "50", "0"])
    # No ticks at the box corners, where the longitude, latitude and depth labels meet.
    ax_3d.set_xticks([22, 24, 26, 28])
    ax_3d.set_yticks([44, 45, 46, 47, 48])
    # Size key: symbol area follows the same rule as the scatter above (s = MW_SIZE Mw^2).
    key = [plt.scatter([], [], s=MW_SIZE * m ** 2, facecolors="none", edgecolors="black", linewidths=0.6)
           for m in (2, 3, 4, 5)]
    ax_3d.legend(key, ["2", "3", "4", "5"], title="ROMPLUS $M_w$", loc="center left", fontsize=FS_TICK,
                 title_fontsize=FS_TICK, frameon=True, framealpha=0.9, borderpad=0.5, labelspacing=0.8,
                 bbox_to_anchor=(0.0, 0.45))
    ax_3d.view_init(elev=20, azim=135)
    ax_3d.grid(True, alpha=0.3)

    norm = Normalize(vmin=0, vmax=200)
    sm = cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Depth (km)", fontsize=FS_LABEL, fontweight="bold")
    print("stations with picks:", len(sel_stations),
          "stations within map bounds:", len(map_stations),
          "events:", len(catalog))
    cbar.ax.tick_params(labelsize=FS_TICK)

    return fig


def _draw_map_base(ax):
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    # Natural Earth land and sea (public domain), as in Fig05. The earlier Esri
    # terrain tiles are not licensed for a CC BY figure.
    # The fills are rasterized: the ocean is one global polygon, and as vectors
    # it would make the PDF about 15 MB. Coastlines and borders stay vector.
    ax.add_feature(cfeature.LAND, facecolor="#f5f0e6", zorder=0, rasterized=True)
    ax.add_feature(cfeature.OCEAN, facecolor="#cfe2f3", zorder=0, rasterized=True)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle="--", zorder=2)
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color="gray",
                      alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator(range(20, 31, 2))
    gl.ylocator = mticker.FixedLocator(range(43, 50, 1))
    gl.xlabel_style = {"size": FS_TICK}
    gl.ylabel_style = {"size": FS_TICK}
    # ESSD writes coordinates as "30 deg N", with a space before the direction.
    gl.xformatter = LongitudeFormatter(degree_symbol="\u00b0 ")
    gl.yformatter = LatitudeFormatter(degree_symbol="\u00b0 ")


if __name__ == "__main__":
    fig = build_figure()
    savefig(fig, "Fig01_Map")
    plt.close(fig)
