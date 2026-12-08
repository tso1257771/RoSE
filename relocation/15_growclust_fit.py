"""How well the start, hypoDD and GrowClust3D locations fit two kinds of differential times (optional step
after 13_growclust.py and 08_hypodd.py).

For the event pairs of a GrowClust3D run that have links (13_growclust.py, links.csv.gz):
  cc     the differential times from cross correlation (the links). links.csv.gz gives them referred to the
         origin times of the run's input; they are turned back into arrival-time differences.
  pick   the differential times of the picks (work/picks_input.csv, final_arrival) at the sites and phases
         that both events of a pair have picks for.
GrowClust3D fits the cc times. With the settings of growclust (rmincut 0, ngoodmin 0) every link enters its
clustering and relocation; rmin (0.6) and delmax (80 km) only choose the links of the rms it prints. hypoDD fits
pick differential times (of its own pairs, within 50 km). cc times are pick differential times corrected by the
lag, so the two kinds are not independent.
For each location set L (start: work/starts.csv; hypoDD: hypodd_events.csv, where hypoDD relocated the event;
GrowClust3D: the run's events.csv) the residual is
  arrival difference - (origin time of a - origin time of b) - (travel time of a - travel time of b)
with L's own origin times and the travel times of the tables of 03_tables.py at L's hypocentres, interpolated
linearly in the grid as GrowClust3D does (the table .json of 13_growclust.py). Station terms cancel.
Anchor: on the links of the rms GrowClust3D prints (both events in one cluster, coefficient >= 0.6, site within
80 km of the midpoint of the pair's input epicentres in the frame), the rms at the GrowClust3D locations must be
the rms GrowClust3D printed (growclust.log), to 0.002 s.
The tables count the pairs whose two events both methods relocated, by phase and by the region of the first
event (gorj: the Gorj box of paper/fig05_relocate.py; vrancea_intermediate; other), for the cc times (all, those of the printed
rms and the others) and the pick times, and for both kinds with each pair's median residual removed (per
location set, over the pair's times of that kind; pairs with one time of the kind are left out). The lags of a pair share a common part (the median lag of the
pair), which acts like a change of origin time: GrowClust3D takes it into its origin times, hypoDD, fitted to
picks, does not. Removing the pair's median leaves the part of the residual that changes from site to site.

--holdout FULL: RUN is a run of 13_growclust.py --drop-sites on the same events as the run FULL. The links of
FULL at the dropped sites, which RUN did not have, are scored at the start, hypoDD, FULL's GrowClust3D and RUN's
GrowClust3D locations, on the pairs whose two events hypoDD and both runs relocated, by site and phase: as they
are, and less the pair's median residual over its links at the other sites (pairs without such links are left
out of the second and counted).

Usage: 15_growclust_fit.py RUN [--holdout FULL]   (RUN: a folder of 13_growclust.py, e.g. work/growclust/starts-stream)
Writes RUN/fit.json and RUN/fit_residuals.csv.gz (one row per differential time with its residuals), or with
--holdout RUN/holdout.json.
"""
import argparse
import importlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

import common as C


def utc_epoch(values):
    t = pd.to_datetime(pd.Series(values), utc=True, format="ISO8601")
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(float)


def read_events(path):
    e = pd.read_csv(path, dtype={"event_id": str}).set_index("event_id")
    return e.assign(time=utc_epoch(e["time"]))


def location_sets(run):
    cols = ["time", "latitude", "longitude", "depth"]
    st = pd.read_csv(C.WORK / "starts.csv", dtype={"event_id": str}).set_index("event_id")
    hyp = read_events(C.OUT / "hypodd_events.csv")
    gc = read_events(run / "events.csv")
    return {"start": st[cols].astype(float), "hypoDD": hyp[cols], "GrowClust3D": gc[cols]}, hyp["relocated"], gc


def input_origins(info):
    """Origin times (epoch s) and epicentres of the run's input: the starts or the relocated catalogue."""
    if info["start"] == "starts":
        st = pd.read_csv(C.WORK / "starts.csv", dtype={"event_id": str}).set_index("event_id")
        return st["time"].astype(float), st["latitude"], st["longitude"]
    cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str}).set_index("event_index")
    return pd.Series(C.epoch(cat["time"]), index=cat.index), cat["latitude"], cat["longitude"]


def cc_rows(lk, o_in):
    return pd.DataFrame({"a": lk["event_a"], "b": lk["event_b"], "station": lk["station"], "phase": lk["phase"],
                         "cc": lk["cc"], "kind": "cc",
                         "darr": lk["dt"].to_numpy() + o_in.loc[lk["event_a"]].to_numpy()
                         - o_in.loc[lk["event_b"]].to_numpy()})


def residuals(rows, locs, table):
    """rows: a, b (event ids), station, phase, darr (arrival time of a minus that of b, s)."""
    meta = json.loads(table.with_suffix(".json").read_text())
    tt = np.load(table, mmap_mode="r")
    site = {r[0]: i for i, r in enumerate(meta["stations"])}
    axes = [meta["grid0_km"][k] + meta["h_km"] * np.arange(meta["shape"][k]) for k in range(3)]
    proj = C.region().proj()
    xyz = {}
    for name, L in locs.items():
        x, y = proj(L["longitude"].to_numpy(), L["latitude"].to_numpy())
        xyz[name] = pd.DataFrame({"x": x, "y": y, "z": L["depth"].to_numpy(), "t": L["time"].to_numpy()},
                                 index=L.index)
    res = {name: np.full(len(rows), np.nan) for name in locs}
    rows = rows.reset_index(drop=True)
    for (sta, phase), g in rows.groupby(["station", "phase"]):
        f = RegularGridInterpolator(axes, np.asarray(tt["PS".index(phase), site[sta]], float), bounds_error=False)
        for name, P in xyz.items():
            pa, pb = P.loc[g["a"]], P.loc[g["b"]]
            ta, tb = f(pa[["x", "y", "z"]].to_numpy()), f(pb[["x", "y", "z"]].to_numpy())
            res[name][g.index] = (g["darr"].to_numpy() - (pa["t"].to_numpy() - pb["t"].to_numpy()) - (ta - tb))
    return rows.assign(**{f"res_{k}": v for k, v in res.items()})


def stats(r, names):
    out = {"n": len(r)}
    for name in names:
        v = r[f"res_{name}"].dropna().to_numpy()
        out[name] = {"median_abs_s": round(float(np.median(np.abs(v))), 4) if len(v) else None,
                     "rms_s": round(float(np.sqrt(np.mean(v ** 2))), 4) if len(v) else None,
                     "pct_abs_lt_0p05s": round(100 * float(np.mean(np.abs(v) < 0.05)), 1) if len(v) else None}
    return out


def table_of(run):
    info = json.loads((run / "summary.json").read_text())
    table = C.TABLES / "growclust_table" / info["table"]
    assert table.with_suffix(".json").exists(), "run 13_growclust.py first (it writes the table .json)"
    return info, table


def holdout(run, full):
    info, table = table_of(run)
    drop = info["dropped_sites"]
    assert drop, f"{run.name} dropped no sites"
    locs, hyp_rel, gc = location_sets(run)
    gfull = read_events(full / "events.csv")
    locs = {"start": locs["start"], "hypoDD": locs["hypoDD"],
            "GrowClust3D, all sites": gfull[["time", "latitude", "longitude", "depth"]],
            "GrowClust3D, without the site": locs["GrowClust3D"]}
    o_in, _, _ = input_origins(info)
    lk = pd.read_csv(full / "links.csv.gz", dtype={"event_a": str, "event_b": str})
    held = lk[lk["station"].isin(drop)][["event_a", "event_b"]].drop_duplicates()
    lk = lk.merge(held, on=["event_a", "event_b"])            # every link of the pairs with a held-out link
    rows = residuals(cc_rows(lk, o_in), locs, table)
    ok = (hyp_rel.loc[rows["a"]].to_numpy() & hyp_rel.loc[rows["b"]].to_numpy()
          & gc.loc[rows["a"], "relocated"].to_numpy() & gc.loc[rows["b"], "relocated"].to_numpy()
          & gfull.loc[rows["a"], "relocated"].to_numpy() & gfull.loc[rows["b"], "relocated"].to_numpy())
    rows = rows[ok]
    out = rows["station"].isin(drop)
    other = rows[~out].groupby(["a", "b"])[[f"res_{k}" for k in locs]].median()
    held = rows[out].join(other, on=["a", "b"], rsuffix="_other")
    has = held[f"res_{next(iter(locs))}_other"].notna()
    corr = held[has].assign(**{f"res_{k}": held.loc[has, f"res_{k}"] - held.loc[has, f"res_{k}_other"] for k in locs})
    tables = {f"{sta}|{ph}": stats(g, locs) for (sta, ph), g in held.groupby(["station", "phase"])}
    tables_corr = {f"{sta}|{ph}": stats(g, locs) for (sta, ph), g in corr.groupby(["station", "phase"])}
    report = {"run": run.name, "full": full.name, "dropped_sites": drop,
              "relocated_without_the_site": int(gc["relocated"].sum()),
              "relocated_all_sites": int(gfull["relocated"].sum()),
              "held_out_links": int(len(held)), "held_out_links_without_links_at_other_sites": int((~has).sum()),
              "tables": tables, "tables_less_pair_median_at_other_sites": tables_corr}
    C.write_json(run / "holdout.json", report)
    print(json.dumps(report, indent=1))


def fit(run):
    info, table = table_of(run)
    locs, hyp_rel, gc = location_sets(run)
    o_in, lat_in, lon_in = input_origins(info)
    lk = pd.read_csv(run / "links.csv.gz", dtype={"event_a": str, "event_b": str})
    cc = cc_rows(lk, o_in)
    pk = pd.read_csv(C.WORK / "picks_input.csv", dtype={"event_id": str})
    pairs = lk[["event_a", "event_b"]].drop_duplicates()
    pp = (pairs.merge(pk.rename(columns={"event_id": "event_a", "time": "t_a"}), on="event_a")
          .merge(pk.rename(columns={"event_id": "event_b", "time": "t_b"}), on=["event_b", "station", "phase"]))
    pick = pd.DataFrame({"a": pp["event_a"], "b": pp["event_b"], "station": pp["station"], "phase": pp["phase"],
                         "cc": np.nan, "kind": "pick", "darr": pp["t_a"].to_numpy() - pp["t_b"].to_numpy()})
    rows = residuals(pd.concat([cc, pick], ignore_index=True), locs, table)

    # anchor: GrowClust3D's own rms
    sites = pd.read_csv(C.TABLES / "sites_xyz.csv").set_index("station")
    proj = C.region().proj()
    xa, ya = proj(lon_in.loc[rows["a"]].to_numpy(), lat_in.loc[rows["a"]].to_numpy())
    xb, yb = proj(lon_in.loc[rows["b"]].to_numpy(), lat_in.loc[rows["b"]].to_numpy())
    sdist = np.hypot(0.5 * (xa + xb) - sites.loc[rows["station"], "x_km"].to_numpy(),
                     0.5 * (ya + yb) - sites.loc[rows["station"], "y_km"].to_numpy())
    cl = gc["cluster"]
    same = (cl.loc[rows["a"]].to_numpy() == cl.loc[rows["b"]].to_numpy()) & gc.loc[rows["a"], "relocated"].to_numpy()
    good = (rows["kind"] == "cc").to_numpy() & same & (rows["cc"] >= 0.6).to_numpy() & (sdist <= 80.0)
    log = (run / "run" / "growclust.log").read_text()
    printed = {ph: float(re.search(rf"RMS differential time residual \({ph}-phase\):\s+([\d.]+)", log).group(1))
               for ph in "PS"}
    n_printed = {ph: int(re.search(rf"Number of xcor data used \({ph}-phase\):\s+(\d+)", log).group(1)) for ph in "PS"}
    anchor = {}
    for ph in "PS":
        v = rows.loc[good & (rows["phase"] == ph).to_numpy(), "res_GrowClust3D"].to_numpy()
        anchor[ph] = {"links": int(len(v)), "links_printed": n_printed[ph],
                      "rms_s": round(float(np.sqrt(np.nanmean(v ** 2))), 4), "rms_printed_s": printed[ph]}
    print(json.dumps({"anchor": anchor}))
    assert all(abs(anchor[ph]["rms_s"] - printed[ph]) <= 0.002 for ph in "PS"), anchor

    # pairs whose two events both methods relocated
    gc_rel = gc["relocated"].astype(bool)
    both = (gc_rel.loc[rows["a"]].to_numpy() & gc_rel.loc[rows["b"]].to_numpy()
            & hyp_rel.loc[rows["a"]].to_numpy() & hyp_rel.loc[rows["b"]].to_numpy())
    cm = importlib.import_module("14_growclust_compare")
    catalog = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str})
    gorj = set(catalog.loc[cm.gorj_box(catalog), "event_index"])
    cls = pd.read_csv(C.WORK / "seeds.csv", dtype={"event_id": str}).set_index("event_id")["depth_class"]
    region = np.where(rows["a"].isin(gorj), "gorj",
                      np.where(cls.loc[rows["a"]].to_numpy() == "vrancea_intermediate", "vrancea_intermediate", "other"))
    rows = rows.assign(both_relocated=both, region=region, in_growclust3d_rms=good)
    res = [f"res_{k}" for k in locs]
    grouped = rows.groupby(["kind", "a", "b"])[res]
    centred = rows[res] - grouped.transform("median")                     # less each pair's median
    centred[(grouped.transform("size") < 2).to_numpy()] = np.nan         # a pair with one time has nothing left
    subsets = {"cc": rows["kind"] == "cc", "cc_in_growclust3d_rms": (rows["kind"] == "cc") & good,
               "cc_outside_growclust3d_rms": (rows["kind"] == "cc") & ~good, "pick": rows["kind"] == "pick",
               "cc_less_pair_median": rows["kind"] == "cc", "pick_less_pair_median": rows["kind"] == "pick"}
    tables = {}
    for kind, sub in subsets.items():
        r = rows.assign(**centred) if kind.endswith("_less_pair_median") else rows
        for reg in ("all", "gorj", "vrancea_intermediate", "other"):
            for ph in "PS":
                m = both & sub.to_numpy() & (rows["phase"] == ph).to_numpy()
                if reg != "all":
                    m &= region == reg
                tables[f"{kind}|{reg}|{ph}"] = stats(r[m], locs)
    report = {"run": run.name, "anchor_growclust_rms": anchor, "pairs": len(pairs),
              "pairs_both_relocated": int(rows.loc[both, ["a", "b"]].drop_duplicates().shape[0]),
              "differential_times": rows["kind"].value_counts().to_dict(), "tables": tables}
    C.write_json(run / "fit.json", report)
    rows.drop(columns=["darr"]).to_csv(run / "fit_residuals.csv.gz", index=False, float_format="%.5f")
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--holdout", help="the run on the same events with every site")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    if args.holdout:
        holdout(run, Path(args.holdout).resolve())
    else:
        fit(run)


if __name__ == "__main__":
    main()
