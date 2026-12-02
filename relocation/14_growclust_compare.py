"""GrowClust3D (13_growclust.py) against hypoDD (08_hypodd.py), on the events that both relocated.

For each GrowClust3D run folder: the events that GrowClust3D relocated in clusters of two or more events,
those that hypoDD relocated (hypodd_events.csv, relocated), and those both relocated; on the events both
relocated, the median horizontal and depth distance between the two locations and the median shift of
each from the start (work/starts.csv). Then the spreads that paper/fig05_relocate.py prints, on the same
events in the start, hypoDD and GrowClust3D locations: across the Vrancea section, the across strike MAD
and the 5-95 % depth range of the hypocentres deeper than 60 km in its corridor; along the Gorj section, the
number in its corridor, the median depth, the across strike MAD and the depth MAD (MAD = 1.4826 times the
median absolute deviation). The two sections are those of Fig. 5, built from the relocated catalogue
(catalog.csv); the profile functions are copies of those of fig05_relocate.py (which needs cartopy), and
the script first checks that they give the numbers fig05_relocate.py printed for catalog.csv
(fig05_relocate.out in ROSE_PAPER_OUT; the figure script is not in this repository yet). For the Gorj events that GrowClust3D relocated in clusters
(the events of the Gorj box of Fig. 5): their number and the number in their most common cluster; and, for
those that hypoDD relocated too, the percentage of their depths within 0.05 km of a depth node of the tables
(3 km grid from -3 km) in the start, hypoDD and GrowClust3D locations, against the percentage for depths spread
evenly (a test without power when the depths sit within one cell, as here: the start depths fail it too).
The run that starts from the relocated catalogue starts from hypoDD's locations, so its distances to hypoDD
are shifts from its own input.
--pair A B (repeatable): two runs on the same events, e.g. the Gorj events with the 3 km grid and with 1-D ray
tracing (13_growclust.py --travel-times): on the events both relocated, the median epicentral and absolute
depth distance, the median depth difference, the correlation of the depths and, for each run, the depth MAD,
the 5-95 % depth range and the share of depths within 0.5 km of the median depth.

Usage: 14_growclust_compare.py RUN [RUN ...] [--pair A B ...]   (RUN: a folder of 13_growclust.py)
Writes work/growclust/compare.json and prints it.
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

R_EARTH = 6371.0
KM = 111.19
PAPER_OUT = Path(os.environ.get("ROSE_PAPER_OUT", C.REPO / "outputs" / "paper"))


# ---- copies of paper/fig05_relocate.py (_xy, _lonlat, make_profile, project), checked below
def _xy(lon, lat, lon_ref, lat_ref):
    lat_mean = np.deg2rad((np.asarray(lat) + lat_ref) / 2.0)
    return (np.deg2rad(np.asarray(lon) - lon_ref) * R_EARTH * np.cos(lat_mean),
            np.deg2rad(np.asarray(lat) - lat_ref) * R_EARTH)


def _lonlat(x, y, lon_ref, lat_ref):
    lat = lat_ref + np.rad2deg(y / R_EARTH)
    lat_mean = np.deg2rad((lat + lat_ref) / 2.0)
    return lon_ref + np.rad2deg(x / (R_EARTH * np.cos(lat_mean))), lat


def make_profile(lon, lat, half_length_km, corridor_km, along_strike):
    lon_c, lat_c = float(np.median(lon)), float(np.median(lat))
    x, y = _xy(lon, lat, lon_c, lat_c)
    w, v = np.linalg.eigh(np.cov(np.vstack([x, y])))
    strike = v[:, np.argmax(w)]
    direction = strike if along_strike else np.array([-strike[1], strike[0]])
    if direction[1] < 0:
        direction = -direction
    if not along_strike and direction[0] < 0:
        direction = -direction
    lon0, lat0 = _lonlat(*(-half_length_km * direction), lon_c, lat_c)
    lon1, lat1 = _lonlat(*(half_length_km * direction), lon_c, lat_c)
    return {"lon0": float(lon0), "lat0": float(lat0), "lon1": float(lon1), "lat1": float(lat1),
            "corridor_km": corridor_km}


def project(lon, lat, p):
    px, py = _xy(lon, lat, p["lon0"], p["lat0"])
    ex, ey = _xy(p["lon1"], p["lat1"], p["lon0"], p["lat0"])
    length = float(np.hypot(ex, ey))
    ux, uy = ex / length, ey / length
    return px * ux + py * uy, -px * uy + py * ux, length


def mad(v):
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def gorj_box(cat):
    t = pd.to_datetime(cat["time"])
    return ((t >= "2023-01-01") & (cat["depth"] < 60) & cat["latitude"].between(45.05, 45.25)
            & cat["longitude"].between(23.0, 23.3)).to_numpy()


def sections(cat):
    """The two sections of Fig. 5, from the relocated catalogue."""
    deep = cat[cat["depth"] >= 60]
    vrancea = make_profile(deep["longitude"], deep["latitude"], 75.0, 40.0, along_strike=False)
    g = cat[gorj_box(cat)]
    gorj = make_profile(g["longitude"], g["latitude"], 8.0, 4.0, along_strike=True)
    return vrancea, gorj


def in_corridor(loc, p):
    """Rows in the corridor of p, their position along p and their offset from it (km)."""
    a, x, length = project(loc["longitude"].to_numpy(), loc["latitude"].to_numpy(), p)
    return (np.abs(x) <= p["corridor_km"]) & (a >= 0) & (a <= length), a, x


def vrancea_stats(loc, p):
    sel, a, _ = in_corridor(loc, p)        # the Vrancea section runs across strike: along it is across strike
    d = sel & (loc["depth"].to_numpy() >= 60)
    z = loc["depth"].to_numpy()[d]
    if not d.any():
        return {"n_deeper_than_60km_in_corridor": 0}
    return {"n_deeper_than_60km_in_corridor": int(d.sum()), "across_strike_mad_km": round(mad(a[d]), 2),
            "depth_5_95_km": [round(float(np.percentile(z, 5)), 1), round(float(np.percentile(z, 95)), 1)]}


def gorj_stats(loc, p):
    sel, _, x = in_corridor(loc, p)        # the Gorj section runs along strike: the offset is across strike
    z = loc["depth"].to_numpy()[sel]
    if not sel.any():
        return {"n_in_corridor": 0}
    return {"n_in_corridor": int(sel.sum()), "median_depth_km": round(float(np.median(z)), 2),
            "across_strike_mad_km": round(mad(x[sel]), 2), "depth_mad_km": round(mad(z), 2)}


def check_against_fig05(cat, vrancea, gorj):
    """The copies give the relocated numbers that fig05_relocate.py printed for catalog.csv."""
    out = (PAPER_OUT / "fig05_relocate.out").read_text()
    v = vrancea_stats(cat, vrancea)
    m = re.search(r"relocated: across strike MAD of hypocenters deeper than 60 km ([\d.]+) km", out)
    assert m and f"{v['across_strike_mad_km']:.1f}" == m.group(1), (v, m and m.group(1))
    t = pd.to_datetime(cat["time"])
    t0 = t[cat["event_index"] == "2023_0000780"].iloc[0]
    g = cat[gorj_box(cat) & (t >= t0).to_numpy()]          # Fig. 5 draws the section from the mainshock on
    s = gorj_stats(g, gorj)
    m = re.search(r"Gorj section relocated: n (\d+), median depth ([\d.]+) km.*across strike MAD ([\d.]+) km, "
                  r"depth MAD ([\d.]+) km", out)
    assert m and (str(s["n_in_corridor"]), f"{s['median_depth_km']:.1f}", f"{s['across_strike_mad_km']:.2f}",
                  f"{s['depth_mad_km']:.2f}") == m.groups(), (s, m and m.groups())
    return {"vrancea": v, "gorj_from_mainshock": s}


def distance(a, b):
    """Epicentral distance and depth difference (km) between rows of a and of b."""
    epi = np.hypot((b["latitude"].to_numpy() - a["latitude"].to_numpy()) * KM,
                   (b["longitude"].to_numpy() - a["longitude"].to_numpy()) * KM
                   * np.cos(np.radians(a["latitude"].to_numpy())))
    return epi, b["depth"].to_numpy() - a["depth"].to_numpy()


def node_pct(depth):
    z = np.asarray(depth, float) - C.BOX["depth_km"][0]
    return round(100 * float(np.mean(np.abs(z - C.H_KM * np.round(z / C.H_KM)) < 0.05)), 1)


def depth_shape(z):
    z = np.asarray(z, float)
    return {"depth_mad_km": round(mad(z), 2),
            "depth_5_95_km": [round(float(np.percentile(z, 5)), 2), round(float(np.percentile(z, 95)), 2)],
            "pct_within_0p5km_of_median": round(100 * float(np.mean(np.abs(z - np.median(z)) <= 0.5)), 1)}


def compare_pair(a, b):
    """Two runs on the same events: distances between them on the events both relocated."""
    ga = pd.read_csv(a / "events.csv", dtype={"event_id": str}).set_index("event_id")
    gb = pd.read_csv(b / "events.csv", dtype={"event_id": str}).set_index("event_id")
    ids = sorted(set(ga.index[ga["relocated"]]) & set(gb.index[gb["relocated"]]))
    e, dz = distance(ga.loc[ids], gb.loc[ids])
    return {"a": a.name, "b": b.name, "relocated_a": int(ga["relocated"].sum()),
            "relocated_b": int(gb["relocated"].sum()), "both": len(ids),
            "median_epicentral_distance_km": round(float(np.median(e)), 3),
            "median_abs_depth_difference_km": round(float(np.median(np.abs(dz))), 3),
            "median_depth_b_minus_a_km": round(float(np.median(dz)), 3),
            "depth_correlation": round(float(np.corrcoef(ga.loc[ids, "depth"], gb.loc[ids, "depth"])[0, 1]), 3),
            "a_depths": depth_shape(ga.loc[ids, "depth"]), "b_depths": depth_shape(gb.loc[ids, "depth"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pair", nargs=2, action="append", default=[])
    args = ap.parse_args()
    runs = [Path(r).resolve() for r in args.runs]
    cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str})
    vrancea, gorj = sections(cat)
    report = {"sections": {"vrancea": vrancea, "gorj": gorj},
              "check_fig05_relocated_catalogue": check_against_fig05(cat, vrancea, gorj), "runs": {}}
    starts = pd.read_csv(C.WORK / "starts.csv", dtype={"event_id": str}).set_index("event_id")
    hyp = pd.read_csv(C.OUT / "hypodd_events.csv", dtype={"event_id": str}).set_index("event_id")
    gorj_ids = set(cat.loc[gorj_box(cat), "event_index"])
    for run in runs:
        gc = pd.read_csv(run / "events.csv", dtype={"event_id": str}).set_index("event_id")
        info = json.loads((run / "summary.json").read_text())
        both = sorted(set(gc.index[gc["relocated"]]) & set(hyp.index[hyp["relocated"]]))
        locs = {"start": starts.loc[both], "hypoDD": hyp.loc[both], "GrowClust3D": gc.loc[both]}
        e_hg, z_hg = distance(locs["hypoDD"], locs["GrowClust3D"])
        row = {"start": info["start"], "instrument": info["instrument"], "events": len(gc),
               "growclust_relocated": int(gc["relocated"].sum()),
               "hypodd_relocated_of_these": int(hyp.loc[gc.index, "relocated"].sum()), "both": len(both),
               "median_epicentral_distance_hypodd_growclust_km": round(float(np.median(e_hg)), 3),
               "median_abs_depth_difference_hypodd_growclust_km": round(float(np.median(np.abs(z_hg))), 3),
               "median_depth_growclust_minus_hypodd_km": round(float(np.median(z_hg)), 3)}
        for name in ("hypoDD", "GrowClust3D"):
            e, z = distance(locs["start"], locs[name])
            row[f"median_epicentral_shift_from_start_{name}_km"] = round(float(np.median(e)), 3)
            row[f"median_depth_shift_from_start_{name}_km"] = round(float(np.median(z)), 3)
        row["vrancea_same_events"] = {k: vrancea_stats(v, vrancea) for k, v in locs.items()}
        g = [i for i in both if i in gorj_ids]
        row["gorj_same_events"] = {k: gorj_stats(v.loc[g], gorj) for k, v in locs.items()}
        gz = gc[gc.index.isin(gorj_ids) & gc["relocated"]]
        row["gorj_clustered"] = {
            "events": len(gz), "events_in_their_most_common_cluster": int(gz["cluster"].value_counts().iat[0]),
            "events_hypodd_relocated_too": len(g),
            "pct_within_0p05km_of_a_depth_node": {k: node_pct(v.loc[g, "depth"]) for k, v in locs.items()},
            "pct_for_depths_spread_evenly": round(100 * 0.1 / C.H_KM, 1),
            "depths_hypodd_relocated_too": {k: depth_shape(v.loc[g, "depth"]) for k, v in locs.items()}}
        report["runs"][run.name] = row
    report["pairs"] = [compare_pair(Path(a).resolve(), Path(b).resolve()) for a, b in args.pair]
    C.write_json(C.WORK / "growclust" / "compare.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
