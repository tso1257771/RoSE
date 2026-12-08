"""Fig05_Relocate: bulletin hypocenters against the relocated ones for
the Vrancea intermediate depth nest and the 2023 Gorj Oltenia sequence.

(a) depth sections through the Vrancea nest, drawn perpendicular to the
    strike of the seismic body so the near vertical sheet is seen edge on,
    on a P wave velocity model, and the depth frequency of each catalog
    beside them
(b) map of the 2023 Gorj Oltenia sequence, relocated epicenters colored by
    time since the 14 February 2023 mainshock, with the section trace
    with an inset of Romania that shows both section traces
(c) along strike depth sections of the Gorj sequence, same colors as (b),
    with the P and S velocities of the 1-D model of the relocation beside them

The P model behind the Vrancea sections (--vrancea-model):
  koulakov  Table 2 of Koulakov et al. (2010), the 1-D model of the relocation
            (relocation/koulakov2010_table2.csv, linear in depth as in
            02_velocity.py); output Fig05_Relocate_Koulakov
  martin    the 3-D P model of Martin et al. (2006) with its 8.3 km/s contour,
            read from a local NetCDF file named by MARTIN_VP_NC (variables
            depth in km, latitude, longitude, vp in km/s); the model is not
            part of the release or of this toolkit; output Fig05_Relocate
The Gorj panel shows Table 2 of Koulakov et al. (2010) in both.

The strike of each body is the first principal axis of its epicenters, so
no azimuth is typed in by hand. The script prints the azimuths it used and
the numbers quoted in the text (the across strike spread and depth range in
Vrancea, the Gorj depth medians and across strike spread, and with martin
the share of hypocenters on the fast side of 8.3 km/s).

Input:   the event table of the release (raw_* is the bulletin origin)
Usage:   fig05_relocate.py [--vrancea-model koulakov|martin]
Output:  outputs/paper/Fig05_Relocate_Koulakov.{png,pdf} or Fig05_Relocate.{png,pdf}
"""
import argparse
from dataclasses import dataclass

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from _common import (CATALOG_CSV, KOULAKOV_CSV, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN,
                     MARTIN_VP_NC, savefig)

R_EARTH = 6371.0
# The two catalogs are told apart by the panel and its label, so both take one colour: the colour of the
# Vrancea section trace in the inset. Blue and red mean P and S in fig03_pick_stat.py, and a second colour pair here
# would give them a second meaning.
C_BULLETIN = C_RELOC = "#542788"
# The inset names two section traces, not the two catalogs, so it takes a
# pair of its own.
C_SEC_A, C_SEC_C = "#542788", "#b35806"
# The figure is placed at the full text width of the two column layout, about
# 17 cm, so it is drawn close to that size and the point sizes below are the
# ones the reader sees.
FS_PANEL = 12        # panel letters
FS_LABEL = 9.5       # axis labels and colorbar labels
FS_NOTE = 8.5        # labels inside the axes
FS_TICK = 8.0        # tick labels and the smallest annotations
CMAP_VP = "Greys"           # neutral, so the colored hypocenters stay readable on it
CMAP_TIME = "plasma"        # perceptually uniform; viridis means depth in fig01_map.py
# The two lines of the 1-D model beside the Gorj sections take the P and S colours of fig03_pick_stat.py,
# so P and S have one colour pair in the paper.
C_VP, C_VS = "#2f6f9f", "#c0504d"
GORJ_MAINSHOCK = "2023_0000780"
DAYS_MAX = 180.0


@dataclass
class Profile:
    name: str
    lon0: float
    lat0: float
    lon1: float
    lat1: float
    corridor_km: float
    depth_min: float
    depth_max: float
    azimuth_deg: float


def _xy(lon, lat, lon_ref, lat_ref):
    lat_mean = np.deg2rad((np.asarray(lat) + lat_ref) / 2.0)
    x = np.deg2rad(np.asarray(lon) - lon_ref) * R_EARTH * np.cos(lat_mean)
    y = np.deg2rad(np.asarray(lat) - lat_ref) * R_EARTH
    return x, y


def _lonlat(x, y, lon_ref, lat_ref):
    lat = lat_ref + np.rad2deg(y / R_EARTH)
    lat_mean = np.deg2rad((lat + lat_ref) / 2.0)
    lon = lon_ref + np.rad2deg(x / (R_EARTH * np.cos(lat_mean)))
    return lon, lat


def make_profile(name, lon, lat, half_length_km, corridor_km, depth_min,
                 depth_max, along_strike):
    """Profile through the centroid of (lon, lat), along or across the
    first principal axis of the epicenters."""
    lon_c, lat_c = float(np.median(lon)), float(np.median(lat))
    x, y = _xy(lon, lat, lon_c, lat_c)
    cov = np.cov(np.vstack([x, y]))
    w, v = np.linalg.eigh(cov)
    strike = v[:, np.argmax(w)]
    direction = strike if along_strike else np.array([-strike[1], strike[0]])
    if direction[1] < 0:            # point the profile northward
        direction = -direction
    if not along_strike and direction[0] < 0:   # across strike: point east
        direction = -direction
    az = (np.degrees(np.arctan2(direction[0], direction[1])) + 360.0) % 360.0
    x0, y0 = -half_length_km * direction
    x1, y1 = half_length_km * direction
    lon0, lat0 = _lonlat(x0, y0, lon_c, lat_c)
    lon1, lat1 = _lonlat(x1, y1, lon_c, lat_c)
    return Profile(name, float(lon0), float(lat0), float(lon1), float(lat1),
                   corridor_km, depth_min, depth_max, float(az))


def project(lon, lat, p: Profile):
    px, py = _xy(lon, lat, p.lon0, p.lat0)
    ex, ey = _xy(p.lon1, p.lat1, p.lon0, p.lat0)
    length = float(np.hypot(ex, ey))
    ux, uy = ex / length, ey / length
    along = px * ux + py * uy
    across = -px * uy + py * ux
    return along, across, length


def koulakov_vp_vs(z):
    """Vp and Vs (km/s) of Table 2 of Koulakov et al. (2010) at depths z (km), linear in depth."""
    k = pd.read_csv(KOULAKOV_CSV, comment="#")
    return (np.interp(z, k.depth_km, k.vp_kms), np.interp(z, k.depth_km, k.vs_kms))


def vrancea_vp(p: "Profile", kind, n_along=220, n_depth=90):
    """Vp on the section (depth x along) and a function giving Vp at (depth, lat, lon), or None."""
    _, _, length = project(np.array([p.lon0]), np.array([p.lat0]), p)
    along = np.linspace(0, length, n_along)
    if kind == "koulakov":
        depth_axis = np.linspace(p.depth_min, p.depth_max, n_depth)
        vp = koulakov_vp_vs(depth_axis)[0]
        return along, depth_axis, np.repeat(vp[:, None], n_along, axis=1), None
    if MARTIN_VP_NC is None:
        raise SystemExit("--vrancea-model martin reads the Martin et al. (2006) P model: set MARTIN_VP_NC to a "
                         "NetCDF file of it (depth, latitude, longitude, vp)")
    import h5py  # the file is NetCDF4, so h5py reads it without the netCDF library
    from scipy.interpolate import RegularGridInterpolator
    with h5py.File(MARTIN_VP_NC, "r") as ds:
        depths = ds["depth"][()].astype(float)
        lats = ds["latitude"][()].astype(float)
        lons = ds["longitude"][()].astype(float)
        vp = ds["vp"][()].astype(float)
    interp = RegularGridInterpolator((depths, lats, lons), vp, bounds_error=False, fill_value=np.nan)
    ex, ey = _xy(p.lon1, p.lat1, p.lon0, p.lat0)
    ux, uy = ex / length, ey / length
    lon_axis, lat_axis = _lonlat(along * ux, along * uy, p.lon0, p.lat0)
    depth_axis = np.linspace(max(p.depth_min, depths.min()), min(p.depth_max, depths.max()), n_depth)
    dd, _ = np.meshgrid(depth_axis, np.arange(n_along), indexing="ij")
    pts = np.stack([dd.ravel(), np.broadcast_to(lat_axis, dd.shape).ravel(),
                    np.broadcast_to(lon_axis, dd.shape).ravel()], axis=-1)
    return along, depth_axis, interp(pts).reshape(dd.shape), interp


def build_figure(kind="koulakov"):
    cat = pd.read_csv(CATALOG_CSV).dropna(
        subset=["latitude", "longitude", "depth", "raw_lat", "raw_lon", "raw_depth"])
    cat["time"] = pd.to_datetime(cat["time"], errors="coerce")
    cat["raw_time"] = pd.to_datetime(cat["raw_time"], errors="coerce")

    deep = cat[cat.depth >= 60]
    vrancea = make_profile("Vrancea", deep.longitude, deep.latitude, 75.0, 40.0,
                           50.0, 200.0, along_strike=False)
    t0 = cat.loc[cat.event_index == GORJ_MAINSHOCK, "time"].iloc[0]
    gorj_box = cat[(cat.time >= "2023-01-01") & (cat.depth < 60)
                   & cat.latitude.between(45.05, 45.25)
                   & cat.longitude.between(23.0, 23.3)]
    gorj = make_profile("Gorj", gorj_box.longitude, gorj_box.latitude, 8.0, 4.0,
                        0.0, 25.0, along_strike=True)
    # the bulletin set of the Gorj sections is selected by the bulletin hypocenters and origin times
    t0_raw = cat.loc[cat.event_index == GORJ_MAINSHOCK, "raw_time"].iloc[0]
    gorj_raw = cat[(cat.raw_time >= "2023-01-01") & (cat.raw_depth < 60)
                   & cat.raw_lat.between(45.05, 45.25)
                   & cat.raw_lon.between(23.0, 23.3)]
    print(f"Vrancea section azimuth {vrancea.azimuth_deg:.0f} deg, "
          f"Gorj section azimuth {gorj.azimuth_deg:.0f} deg")

    fig = plt.figure(figsize=(7.5, 5.8))
    outer = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.0], height_ratios=[1.12, 1.0],
                             wspace=0.21, left=0.075, right=0.925, top=0.86,
                             bottom=0.11, hspace=0.30)
    gs_left = outer[:, 0].subgridspec(2, 2, width_ratios=[1.0, 0.17],
                                      hspace=0.12, wspace=0.14)
    # The locator map only has to show where the two sections are, so it takes the free
    # space above the epicenter panel rather than a column of its own.
    gs_right_top = outer[0, 1].subgridspec(1, 1)
    # The 1-D model of the relocation sits beside the relocated section, with
    # its name in the cell above it.
    gs_right_bot = outer[1, 1].subgridspec(2, 2, width_ratios=[1.0, 0.30], hspace=0.12,
                                           wspace=0.10)

    ax_a_top = fig.add_subplot(gs_left[0, 0])
    ax_a_bot = fig.add_subplot(gs_left[1, 0], sharex=ax_a_top, sharey=ax_a_top)
    ax_h_top = fig.add_subplot(gs_left[0, 1], sharey=ax_a_top)
    ax_h_bot = fig.add_subplot(gs_left[1, 1], sharey=ax_a_top)
    _vrancea_panels(fig, ax_a_top, ax_a_bot, ax_h_top, ax_h_bot, cat, vrancea, kind)

    ax_b = fig.add_subplot(gs_right_top[0, 0])
    # The locator map sits above (b), not inside it: inside the map every corner hides Gorj epicenters.
    ax_c = fig.add_axes([0.60, 0.905, 0.28, 0.088], projection=ccrs.PlateCarree())
    ax_c.set_facecolor("white")
    ax_d_top = fig.add_subplot(gs_right_bot[0, 0])
    ax_d_bot = fig.add_subplot(gs_right_bot[1, 0], sharex=ax_d_top, sharey=ax_d_top)
    ax_v = fig.add_subplot(gs_right_bot[1, 1], sharey=ax_d_bot)
    ax_v_label = fig.add_subplot(gs_right_bot[0, 1])
    norm = Normalize(vmin=0.0, vmax=DAYS_MAX)
    sc = _gorj_map(ax_b, gorj_box, gorj, t0, norm)
    _gorj_sections(ax_d_top, ax_d_bot, gorj_raw, gorj_box, gorj, t0_raw, t0, norm)
    _map_panel(ax_c, cat, vrancea, gorj)
    _koulakov_profile(ax_v, ax_v_label, gorj)

    # (b) and (c) share this scale, so the bar spans both of them.
    bbox = ax_d_bot.get_position()
    top = ax_b.get_position()
    cax = fig.add_axes([0.937, bbox.y0, 0.014, top.y1 - bbox.y0])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("Days since the 14 February 2023 mainshock", fontsize=FS_LABEL,
                   fontweight="bold")
    cax.tick_params(labelsize=FS_TICK)

    # The locator map is an inset of (b) and carries its own title, so it takes
    # no panel letter of its own.
    for ax, tag, dx, dy in ((ax_a_top, "(a)", -0.125, 1.32), (ax_b, "(b)", -0.145, 1.06),
                            (ax_d_top, "(c)", -0.175, 1.12)):
        ax.text(dx, dy, tag, transform=ax.transAxes, fontsize=FS_PANEL,
                fontweight="bold", va="bottom", ha="left")
    return fig


def _vrancea_panels(fig, ax_top, ax_bot, ax_h_top, ax_h_bot, cat, p: Profile, kind):
    along, depth_axis, vp_grid, interp = vrancea_vp(p, kind)
    a_raw, x_raw, length = project(cat.raw_lon.values, cat.raw_lat.values, p)
    a_new, x_new, _ = project(cat.longitude.values, cat.latitude.values, p)
    sel_raw = (np.abs(x_raw) <= p.corridor_km) & (a_raw >= 0) & (a_raw <= length)
    sel_new = (np.abs(x_new) <= p.corridor_km) & (a_new >= 0) & (a_new <= length)
    z_raw, z_new = cat.raw_depth.values, cat.depth.values

    if interp is None:
        print(f"Vrancea corridor: {int(sel_raw.sum())} bulletin, {int(sel_new.sum())} relocated; "
              f"deeper than 60 km: bulletin {int((sel_raw & (z_raw >= 60)).sum())}, "
              f"relocated {int((sel_new & (z_new >= 60)).sum())}")
    else:
        # share of intermediate depth hypocenters on the fast side of 8.3 km/s in the 3-D model
        deep_new = sel_new & (z_new >= 60)
        vp_at = interp(np.stack([z_new[deep_new], cat.latitude.values[deep_new],
                                 cat.longitude.values[deep_new]], axis=-1))
        ok = np.isfinite(vp_at)
        print(f"Vrancea corridor: {int(sel_raw.sum())} bulletin, {int(sel_new.sum())} relocated; "
              f"relocated deeper than 60 km with Vp sampled: {int(ok.sum())}, "
              f"Vp > 8.3 km/s at hypocenter: {100 * (vp_at[ok] > 8.3).mean():.0f}%")
        deep_raw = sel_raw & (z_raw >= 60)
        vp_raw = interp(np.stack([z_raw[deep_raw], cat.raw_lat.values[deep_raw],
                                  cat.raw_lon.values[deep_raw]], axis=-1))
        ok_raw = np.isfinite(vp_raw)
        print(f"  Vp > 8.3 km/s at hypocenter, deeper than 60 km: bulletin "
              f"{100 * (vp_raw[ok_raw] > 8.3).mean():.1f}% of {int(ok_raw.sum())}, relocated "
              f"{100 * (vp_at[ok] > 8.3).mean():.1f}% of {int(ok.sum())}")
    shared = []
    for lab, a, x, z, sel in (("bulletin", a_raw, x_raw, z_raw, sel_raw),
                              ("relocated", a_new, x_new, z_new, sel_new)):
        d = sel & (z >= 60)
        shared.append((cat.event_index.values[d], [a[d]]))
        print(f"  {lab}: across strike MAD of hypocenters deeper than 60 km "
              f"{1.4826 * np.median(np.abs(a[d] - np.median(a[d]))):.1f} km, "
              f"depth 5-95% {np.percentile(z[d], 5):.0f}-{np.percentile(z[d], 95):.0f} km")
    if interp is None:
        _shared_check("Vrancea section, deeper than 60 km", shared)

    bins = np.arange(p.depth_min, p.depth_max + 5, 5)
    hist_max = 0.0
    for ax, axh, sel, a, z, colour, label in (
            (ax_top, ax_h_top, sel_raw, a_raw, z_raw, C_BULLETIN, "Bulletin"),
            (ax_bot, ax_h_bot, sel_new, a_new, z_new, C_RELOC, "Released")):
        im = ax.imshow(vp_grid, extent=[along.min(), along.max(), depth_axis.max(), depth_axis.min()],
                       aspect="auto", cmap=CMAP_VP, vmin=7.8, vmax=8.9,
                       alpha=0.85, interpolation="bilinear", zorder=0)
        if interp is not None:
            # The 8.3 km/s surface is the top of the fast body in the 3-D model, so
            # it is drawn in a color the grey field cannot contain. The 1-D model
            # alternates around 8.3 km/s below 60 km, so it gets no contour.
            cs = ax.contour(along, depth_axis, vp_grid, levels=[8.3], colors="#1b7837",
                            linewidths=1.4, linestyles="-", zorder=4)
            # placed on the rising left flank of the contour, away from the
            # hypocenters, which sit between 60 and 100 km along the section
            ax.clabel(cs, fmt={8.3: "8.3 km s$^{-1}$"}, fontsize=FS_TICK, inline=True,
                      manual=[(30.0, 118.0)])
        ax.scatter(a[sel], z[sel], s=1.2, c=colour, alpha=0.85, edgecolors="none",
                   rasterized=True, zorder=2)
        ax.set_xlim(0, length)
        ax.set_ylim(p.depth_max, p.depth_min)
        ax.set_ylabel("Depth (km)", fontsize=FS_LABEL, fontweight="bold")
        ax.tick_params(labelsize=FS_TICK)
        ax.xaxis.set_major_locator(plt.MultipleLocator(50))
        ax.text(0.025, 0.94, f"{label} hypocenters", transform=ax.transAxes,
                fontsize=FS_NOTE, fontweight="bold", va="top", color="0.1",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9,
                          edgecolor="0.4", linewidth=0.6))
        # depth frequency of this catalog, same corridor, 5 km bins
        counts, _, _ = axh.hist(z[sel], bins=bins, orientation="horizontal",
                                color=colour, alpha=0.9, edgecolor="white",
                                linewidth=0.3)
        hist_max = max(hist_max, float(counts.max()))
        # The section panel beside it is already labelled with the catalog and
        # drawn in the same color, so the histogram carries no second label.
        axh.tick_params(axis="y", labelleft=False)
        axh.tick_params(axis="x", labelsize=FS_TICK)
        axh.xaxis.set_major_locator(plt.MaxNLocator(2))
        axh.spines["top"].set_visible(False)
        axh.spines["right"].set_visible(False)
    # one count axis for both, so the two depth frequencies are comparable
    for axh in (ax_h_top, ax_h_bot):
        axh.set_xlim(0, 1.06 * hist_max)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_bot.set_xlabel("Distance along the section (km)\n"
                      f"azimuth {p.azimuth_deg:.0f}°",
                      fontsize=FS_LABEL, fontweight="bold", linespacing=1.3)
    # "events" sits above the top histogram, where the long axis label of the
    # section below cannot reach it.
    ax_h_top.set_title("events", fontsize=FS_TICK, pad=3)
    ax_h_bot.set_xlabel("events", fontsize=FS_TICK, labelpad=2)

    bbox_top = ax_top.get_position()
    cax = fig.add_axes([bbox_top.x0, bbox_top.y1 + 0.024, bbox_top.width, 0.016])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    source = "Martin et al. (2006)" if interp is not None else "Koulakov et al. (2010), 1-D"
    cbar.set_label(f"P wave velocity (km s$^{{-1}}$)\n{source}", fontsize=FS_LABEL,
                   fontweight="bold", labelpad=7, linespacing=1.3)
    cax.tick_params(labelsize=FS_TICK)
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")


def _days(df, t0):
    return (df.time - t0).dt.total_seconds().to_numpy() / 86400.0


def _gorj_map(ax, g, p: Profile, t0, norm):
    days = _days(g, t0)
    fore = days < 0
    after = (days >= 0)
    ax.scatter(g.longitude[fore], g.latitude[fore], s=3.0, facecolors="none",
               edgecolors="0.4", linewidths=0.4, zorder=2)
    sc = ax.scatter(g.longitude[after], g.latitude[after], s=2.2,
                    c=np.clip(days[after], 0, DAYS_MAX), cmap=CMAP_TIME, norm=norm,
                    edgecolors="none", alpha=0.85, zorder=3, rasterized=True)
    ax.plot([p.lon0, p.lon1], [p.lat0, p.lat1], color="0.1", lw=1.1, zorder=4)
    # A and A' sit just beyond the ends of the trace, clear of the epicenters,
    # and are drawn above everything else: panel (c) is the section along them.
    ux = (p.lon1 - p.lon0) * np.cos(np.deg2rad(45.15))
    uy = p.lat1 - p.lat0
    norm_u = np.hypot(ux, uy)
    ux, uy = 7.0 * ux / norm_u, 7.0 * uy / norm_u
    for lon, lat, lab, sgn in ((p.lon0, p.lat0, "A", -1.0), (p.lon1, p.lat1, "A'", 1.0)):
        ax.annotate(lab, (lon, lat), xytext=(sgn * ux, sgn * uy),
                    textcoords="offset points", fontsize=FS_NOTE,
                    fontweight="bold", ha="center", va="center", zorder=12,
                    bbox=dict(boxstyle="circle,pad=0.18", facecolor="white",
                              edgecolor="0.1", linewidth=0.8))
    big = g.dropna(subset=["Mw_ROMPLUS"]).nlargest(3, "Mw_ROMPLUS")
    labels = (((9, -9), "left"), ((9, -31), "left"), ((-5, 24), "right"))
    for k, (_, r) in enumerate(big.iterrows()):
        ax.scatter(r.longitude, r.latitude, marker="*", s=55, color="white",
                   edgecolors="0.1", linewidths=0.7, zorder=7)
        xytext, ha = labels[k]
        ax.annotate(f"$M_w$ {r.Mw_ROMPLUS:.1f}, {r.time:%d %b}",
                    (r.longitude, r.latitude), xytext=xytext,
                    textcoords="offset points", ha=ha, va="center",
                    fontsize=FS_NOTE, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor="0.4", linewidth=0.6),
                    arrowprops=dict(arrowstyle="-", color="0.3", lw=0.6))
    print("Gorj three largest bulletin Mw:",
          [(r.event_index, f"{r.time:%Y-%m-%d}", round(r.Mw_ROMPLUS, 2))
           for _, r in big.iterrows()])
    print(f"Gorj map: {len(g)} relocated epicenters, {int(fore.sum())} before the mainshock, "
          f"{int((days > DAYS_MAX).sum())} later than {DAYS_MAX:.0f} days (drawn at the top of the scale)")
    ax.set_xlabel("Longitude (° E)", fontsize=FS_LABEL, fontweight="bold")
    ax.set_ylabel("Latitude (° N)", fontsize=FS_LABEL, fontweight="bold", labelpad=1)
    ax.set_title("Gorj 2023, released epicenters", fontsize=FS_LABEL,
                 fontweight="bold", pad=4)
    # Room above the sequence for the locator map, so it covers no epicenters.
    # Only the latitude range is fixed: the equal distance aspect then sets the
    # longitude range from the shape of the panel, with no limits to ignore.
    ax.set_ylim(45.05, 45.30)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(45.15)), adjustable="datalim")
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax.tick_params(labelsize=FS_TICK)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.1))
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    return sc


def _mad(v):
    """Scaled median absolute deviation."""
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def _shared_check(name, sets):
    """Events in both sets, and the largest change of the printed scaled median absolute deviations when only
    those events are used. Each set is (event ids, [coordinate arrays])."""
    ids = [pd.Index(ev) for ev, _ in sets]
    both = ids[0].intersection(ids[1])
    diff = 0.0
    for (_, coords), idx in zip(sets, ids):
        keep = idx.isin(both)
        diff = max(diff, *(abs(_mad(v[keep]) - _mad(v)) for v in coords))
    print(f"{name}: {len(both)} events in both sets, scaled median absolute deviations on them "
          f"differ by at most {diff:.2f} km")


def _gorj_sections(ax_top, ax_bot, g_raw, g_new, p: Profile, t0_raw, t0, norm):
    days_raw = (g_raw.raw_time - t0_raw).dt.total_seconds().to_numpy() / 86400.0
    days_new = _days(g_new, t0)
    a_raw, x_raw, length = project(g_raw.raw_lon.values, g_raw.raw_lat.values, p)
    a_new, x_new, _ = project(g_new.longitude.values, g_new.latitude.values, p)
    sel_raw = (np.abs(x_raw) <= p.corridor_km) & (a_raw >= 0) & (a_raw <= length)
    sel_new = (np.abs(x_new) <= p.corridor_km) & (a_new >= 0) & (a_new <= length)
    shared = []
    for ax, sel, days, g, a, x, z, label, colour in (
            (ax_top, sel_raw, days_raw, g_raw, a_raw, x_raw, g_raw.raw_depth.values, "Bulletin", C_BULLETIN),
            (ax_bot, sel_new, days_new, g_new, a_new, x_new, g_new.depth.values, "Released", C_RELOC)):
        m = sel & (days >= 0)
        shared.append((g.event_index.values[m], [x[m], z[m]]))
        ax.scatter(a[m], z[m], s=0.7, c=np.clip(days[m], 0, DAYS_MAX), cmap=CMAP_TIME,
                   norm=norm, edgecolors="none", alpha=0.85, rasterized=True)
        ax.set_xlim(0, length)
        ax.set_ylim(p.depth_max, p.depth_min)
        ax.set_ylabel("Depth (km)", fontsize=FS_LABEL, fontweight="bold")
        ax.tick_params(labelsize=FS_TICK)
        ax.xaxis.set_major_locator(plt.MultipleLocator(4))
        ax.yaxis.set_major_locator(plt.MultipleLocator(10))
        ax.text(0.02, 0.94, f"{label} hypocenters", transform=ax.transAxes,
                fontsize=FS_NOTE, fontweight="bold", va="top", color="0.1",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9,
                          edgecolor="0.4", linewidth=0.6))
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
        print(f"Gorj section {label}: n {int(m.sum())}, median depth {np.median(z[m]):.1f} km, "
              f"depth 10-90% {np.percentile(z[m], 10):.1f}-{np.percentile(z[m], 90):.1f} km, "
              f"across strike MAD {1.4826 * np.median(np.abs(x[m] - np.median(x[m]))):.2f} km, "
              f"depth MAD {1.4826 * np.median(np.abs(z[m] - np.median(z[m]))):.2f} km")
    _shared_check("Gorj sections", shared)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.text(0.0, 1.03, "A", transform=ax_top.transAxes, fontsize=FS_NOTE,
                fontweight="bold")
    ax_top.text(1.0, 1.03, "A'", transform=ax_top.transAxes, fontsize=FS_NOTE,
                fontweight="bold", ha="right")
    ax_bot.set_xlabel("Distance along the section (km)\n"
                      f"azimuth {p.azimuth_deg:.0f}°",
                      fontsize=FS_LABEL, fontweight="bold", linespacing=1.3)


def _koulakov_profile(ax, ax_label, p: Profile):
    """P and S velocities of the 1-D model of the relocation over the depth range of the Gorj sections,
    with the nodes of Table 2 as dots (the model is linear between them). The lines are labeled where they
    start, and the model and unit are named in the cell above, because an axis label here would run into
    the long label of the section beside it."""
    z = np.linspace(p.depth_min, p.depth_max, 251)
    vp, vs = koulakov_vp_vs(z)
    k = pd.read_csv(KOULAKOV_CSV, comment="#")
    nodes = k[k.depth_km.between(p.depth_min, p.depth_max)]
    for v, vn, colour, lab, dx, ha in ((vp, nodes.vp_kms, C_VP, "P", -0.25, "right"),
                                       (vs, nodes.vs_kms, C_VS, "S", 0.25, "left")):
        ax.plot(v, z, color=colour, lw=1.3)
        ax.plot(vn, nodes.depth_km, "o", color=colour, ms=3.2, zorder=3)
        ax.text(v[0] + dx, p.depth_min + 3.0, lab, color=colour, fontsize=FS_LABEL, fontweight="bold",
                ha=ha, va="center")
    ax.set_xlim(2.8, 7.0)
    ax.xaxis.set_major_locator(plt.MultipleLocator(2))
    ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(axis="x", labelsize=FS_TICK)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax_label.axis("off")
    ax_label.text(0.5, 0.0, "Velocity\n(km s$^{-1}$),\nKoulakov\net al. (2010)", transform=ax_label.transAxes,
                  ha="center", va="bottom", fontsize=FS_TICK, linespacing=1.3)
    for zn, a_vp, a_vs in zip(nodes.depth_km, nodes.vp_kms, nodes.vs_kms):
        print(f"Koulakov node {zn:.0f} km: Vp {a_vp:.2f}, Vs {a_vs:.2f} km/s")


def _map_panel(ax, cat, vrancea: Profile, gorj: Profile):
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    # The coastline and border polygons carry more vertices than a locator map
    # needs, so everything below the section traces is drawn as an image. This
    # keeps the vector file within the size ESSD accepts for a figure.
    ax.set_rasterization_zorder(4)
    ax.add_feature(cfeature.LAND, facecolor="#f5f0e6", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#cfe2f3", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle="--", zorder=2)
    # No coordinate labels. The panel only has to say where in the country the
    # two sections lie, and labels on an inset collide with its parent axes.
    ax.gridlines(draw_labels=False, linewidth=0.4, color="gray", alpha=0.4,
                 linestyle="--")
    ax.scatter(cat.longitude, cat.latitude, s=0.25, c="0.3", alpha=0.35,
               transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
    # Each section is named beside itself. A legend box inside a locator map
    # this size covers more of the map than it explains.
    for p, colour, label, dx, dy, ha in (
            (vrancea, C_SEC_A, "Vrancea (a)", -1.6, 1.6, "center"),
            (gorj, C_SEC_C, "Gorj (b, c)", 1.2, -0.80, "center")):
        ax.plot([p.lon0, p.lon1], [p.lat0, p.lat1], color=colour, linewidth=2.0,
                transform=ccrs.PlateCarree(), zorder=5)
        ax.text((p.lon0 + p.lon1) / 2 + dx, (p.lat0 + p.lat1) / 2 + dy, label,
                color=colour, fontsize=FS_NOTE, fontweight="bold", ha=ha,
                va="center", transform=ccrs.PlateCarree(), zorder=6,
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vrancea-model", choices=["koulakov", "martin"], default="koulakov")
    kind = ap.parse_args().vrancea_model
    fig = build_figure(kind)
    savefig(fig, "Fig05_Relocate" if kind == "martin" else "Fig05_Relocate_Koulakov")
    plt.close(fig)
