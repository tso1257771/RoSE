"""Relative relocation with GrowClust3D on differential times from cross correlation (optional step after
12_growclust_windows.py; run_all.sh does not run it and the release does not use it).

quakeconsensus.pipeline.growclust is used unchanged, with its settings (Settings(), see that module), as
QuakeConsensus notebook 10 uses it: each event is paired with its 20 nearest events within 10 km at the
input locations (event_pairs), the windows of a pair at one site and phase are correlated
(differential_times), and GrowClust3D clusters and relocates the events (run, with the example driver of
GrowClust3D.jl). An event that GrowClust3D joins to no cluster keeps its input location.

Events: those that start from their ADLoc location with station terms in 07_starts.py (start ADLoc), the
locations notebook 10 starts from. The other events keep their location, as in hypoDD. --events limits
the events further (a test run).
Input locations (--start):
  starts   work/starts.csv: the ADLoc locations with station terms, the starts of hypoDD (notebook 10's input)
  catalog  catalog.csv of 09_product.py: the relocated catalogue, after hypoDD
Origin times are those of the input locations; the windows are those of 12_growclust_windows.py.
Instrument (--instrument): growclust takes every window of a site from one instrument, so that the two
windows of a pair come from the same instrument (growclust.site_instruments: the stream with the most
picks). The release holds, for an event at a site, only the trace of the picked stream, and at some sites
two streams were picked during the same months (GZR: BH and HH, event by event, through 2023) or the
instrument changed (DBRR: HH, then EH, in 2023). So:
  site     every window of a site from its stream with the most picks (growclust's rule as written); an
           event picked on another stream of the site has no window there
  stream   every window of the picked stream; the two windows of a link still come from one stream
The stream is part of the key on which two windows are correlated, so a link never joins two streams.
Travel times: the tables of 03_tables.py, written as NonLinLoc grids (growclust.write_grids) for the sites
with links into ROSE_RELOCATION_TABLES/nonlinloc_<table stem>. write_grids and write_control read the grid
and the site positions from the table's .json in the format of quakeconsensus adloc. The .json of
03_tables.py lists only the site names, so a .json in that format is written to
ROSE_RELOCATION_TABLES/growclust_table/ beside a link to the table: grid0_km and h from work/velocity.npz,
the table's shape, and the site positions of sites_xyz.csv (adloc._sites, as 03_tables.py placed them),
each checked against the table and the frame.
Magnitude, which GrowClust3D carries but does not use: ML_ROMPLUS, else ML_NIEP, else 0.
--drop-sites (a hold-out test, 15_growclust_fit.py --holdout): no windows of these sites, so no links.
--travel-times trace (a diagnostic, not growclust's route): GrowClust3D's own 1-D ray tracing of Table 2 of
Koulakov et al. (2010) (the model of the tables, linear between its depths, the 0 km values from -3 km up, flat
earth), with travel-time tables every 0.5 km in depth and 1 km in distance instead of the 3 km grid. The control
file follows example.trace1D.inp of GrowClust3D.jl; the other settings are those of growclust.

Usage: 13_growclust.py --start {starts,catalog} --install DIR [--instrument {site,stream}] [--events FILE]
                       [--travel-times {grid,trace}] [--drop-sites NET.STA,...] [--tag TAG] [--windows DIR]
                       [--threads N]
  --install   the folder of QuakeConsensus scripts/install_growclust3d.sh (with its install.json)
  --windows   the folder of 12_growclust_windows.py (default work/growclust)
Writes WINDOWS/<start>-<instrument>[-<tag>]/: links.csv.gz (the links, with the differential times that the tables predict at
the input locations, as notebook 10), run/ (GrowClust3D's files), events.csv (the columns of notebook 10)
and summary.json (counts, the check of measured against predicted differential times, the distances of
the links' sites, the rms GrowClust3D printed over the links it counts, minutes).
"""
import argparse
import importlib
import json
import re
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from quakeconsensus.pipeline import growclust
from scipy.interpolate import RegularGridInterpolator

import common as C

SET = growclust.DEFAULT
OUT_COLUMNS = ["event_id", "time", "latitude", "longitude", "depth", "magnitude", "relocated",
               "cluster", "cluster_events", "n_dt_p", "n_dt_s", "rms_p", "rms_s", "boot_h_km",
               "boot_z_km", "boot_t_s"]


def qc_table(reg, sites):
    """A link to the tables of 03_tables.py beside a .json in the format of quakeconsensus adloc."""
    from quakeconsensus.pipeline.adloc import ADLoc3D

    npz = C.WORK / "velocity.npz"
    name = ADLoc3D.table_name(sites, npz, reg)
    table = C.TABLES / name
    fp = C.read_json(C.TABLES / "fingerprint.json")
    assert fp["file"] == name and table.exists(), "tables missing: run 03_tables.py"
    tt = np.load(table, mmap_mode="r")
    assert C.table_fingerprint(tt) == fp["sha1_strided"], "tables changed"
    assert C.read_json(table.with_suffix(".json"))["stations"] == sites["station"].tolist()
    xyz = pd.read_csv(C.TABLES / "sites_xyz.csv")
    assert xyz["station"].tolist() == sites["station"].tolist()
    v = np.load(npz)
    grid0, h = v["grid0_km"].astype(float), float(v["h"])
    x, y, z = C.grid_axes(reg)
    assert tt.shape == (2, len(sites), len(x), len(y), len(z)) and h == C.H_KM
    assert np.allclose([x[0], y[0], z[0]], grid0)
    px, py = reg.proj()(sites["longitude"].to_numpy(float), sites["latitude"].to_numpy(float))
    assert np.allclose(px, xyz["x_km"]) and np.allclose(py, xyz["y_km"])
    assert tuple(reg.center) == (C.LAT0, C.LON0) and np.allclose(reg.proj()(C.LON0, C.LAT0), 0.0)
    side = C.TABLES / "growclust_table"
    side.mkdir(parents=True, exist_ok=True)
    link = side / name
    if not link.exists():
        link.symlink_to(table)
    assert link.resolve() == table.resolve()
    link.with_suffix(".json").write_text(json.dumps(
        {"grid0_km": grid0.tolist(), "h_km": h, "shape": list(tt.shape[2:]),
         "stations": xyz[["station", "x_km", "y_km", "z_km"]].round(4).values.tolist(), "table": name},
        indent=1))
    return link


def input_events(kind, ids):
    starts = pd.read_csv(C.WORK / "starts.csv", dtype={"event_id": str}).set_index("event_id")
    cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str}).set_index("event_index")
    keep = starts.index[starts["start"] == "ADLoc"].sort_values()
    if ids is not None:
        keep = keep[keep.isin(ids)]
    if kind == "starts":
        ev = starts.loc[keep, ["time", "latitude", "longitude", "depth"]].astype(float)
        source = pd.Series("ADLoc", index=keep)
    else:
        c = cat.loc[keep]
        ev = pd.DataFrame({"time": C.epoch(c["time"]), "latitude": c["latitude"].astype(float),
                           "longitude": c["longitude"].astype(float), "depth": c["depth"].astype(float)},
                          index=keep)
        source = c["source"]
    ev["magnitude"] = cat["ML_ROMPLUS"].fillna(cat["ML_NIEP"]).reindex(keep).fillna(0.0).to_numpy()
    return ev.rename_axis("event_id").reset_index(), source.value_counts().to_dict()


def predicted(table, events, lk):
    """Differential times (s) that the tables predict at the event locations, interpolated linearly in
    the grid as GrowClust3D does (notebook 10)."""
    meta = json.loads(table.with_suffix(".json").read_text())
    tt = np.load(table, mmap_mode="r")
    site = {row[0]: i for i, row in enumerate(meta["stations"])}
    axes = [meta["grid0_km"][k] + meta["h_km"] * np.arange(meta["shape"][k]) for k in range(3)]
    x, y = C.region().proj()(events["longitude"].to_numpy(), events["latitude"].to_numpy())
    xyz = np.column_stack([x, y, events["depth"].to_numpy()])
    a, b = xyz[lk["a"].to_numpy()], xyz[lk["b"].to_numpy()]
    out = np.full(len(lk), np.nan)
    for (name, phase), g in lk.reset_index(drop=True).groupby(["station", "phase"]):
        f = RegularGridInterpolator(axes, np.asarray(tt["PS".index(phase), site[name]], float),
                                    bounds_error=False)
        out[g.index] = f(a[g.index]) - f(b[g.index])
    return out


TRACE_CONTROL = """****  GrowClust3D control file (1-D ray tracing)  ****
* evlist_fmt (1 = phase, 2 = GrowClust, 3 = HypoInverse)
1
* fin_evlist (event list file name)
{run}/evlist.txt
* stlist_fmt (1: station name, 2: incl. elev)
2
* fin_stlist (station list file name)
{run}/stlist.txt
* xcordat_fmt (1 = text), tdif_fmt (21 = tt2-tt1, 12 = tt1-tt2)
1  12
* fin_xcordat
{run}/xcordat.txt
* ttabsrc: travel time table source ("trace" or "nllgrid")
trace
* fin_vzmdl (model name)
{run}/vzmodel.txt
* fdir_ttab (directory for travel time tables/grids or NONE)
NONE
* projection (proj, ellps, lon0, lat0, rotANG, [latP1, latP2])
aeqd WGS84 {lon0:.6f} {lat0:.6f} 0.0
* vpvs_factor  rayparam_min
  {vpvs:.3f}  0.0
* tt_zmin  tt_zmax  tt_zstep
  {zmin:.1f}  {zmax:.1f}  0.5
* tt_xmin  tt_xmax  tt_xstep
  0.0  {xmax:.1f}  1.0
* rmin  delmax rmsmax
  {rmin:.2f}  {delmax:.1f}  {rmsmax:.2f}
* rpsavgmin, rmincut  ngoodmin   iponly
  {rpsavgmin:.1f}  {rmincut:.1f}  {ngoodmin:d}  {iponly:d}
* nboot  nbranch_min
  {nboot:d}  {nbranch_min:d}
* fout_cat (relocated catalog)
{run}/growclust.cat
* fout_clust (relocated cluster file)
{run}/growclust.clust
* fout_log (program log)
{run}/growclust.log
* fout_boot (bootstrap distribution)
NONE
"""


def write_trace_control(run, reg, ev, sites, labels):
    """The 1-D model and the control file of --travel-times trace."""
    k = C.read_koulakov()
    lines = [f"{C.BOX['depth_km'][0]:7.2f} {k['vp'].iat[0]:6.3f} {k['vs'].iat[0]:6.3f}"]
    lines += [f"{d:7.2f} {vp:6.3f} {vs:6.3f}" for d, vp, vs in k[["depth", "vp", "vs"]].itertuples(index=False)]
    (run / "vzmodel.txt").write_text("\n".join(lines) + "\n")
    s = sites.set_index("station").loc[list(labels)]
    far = max(float(epicentral_km(ev["latitude"].to_numpy(), ev["longitude"].to_numpy(), la, lo).max())
              for la, lo in zip(s["latitude"], s["longitude"], strict=True))
    zmax = min(float(C.BOX["depth_km"][1]), float(np.ceil(ev["depth"].max() / 10.0) * 10.0 + 20.0))
    st = SET.as_dict()
    path = run / "growclust.inp"
    path.write_text(TRACE_CONTROL.format(
        run=run, lon0=reg.center[1], lat0=reg.center[0], zmin=C.BOX["depth_km"][0], zmax=zmax,
        xmax=float(np.ceil(far / 10.0) * 10.0 + 50.0),
        **{k: st[k] for k in ("vpvs", "rmin", "delmax", "rmsmax", "rpsavgmin", "rmincut", "ngoodmin", "iponly",
                               "nboot", "nbranch_min")}))
    return path


def printed_rms(log):
    """The rms and counts GrowClust3D printed in its log over the links it counts."""
    out = {}
    for ph in "PS":
        out[ph] = {"links": int(re.search(rf"Number of xcor data used \({ph}-phase\):\s+(\d+)", log).group(1)),
                   "rms_s": float(re.search(rf"RMS differential time residual \({ph}-phase\):\s+([\d.]+)",
                                            log).group(1))}
    return out


def site_instruments():
    """growclust.site_instruments of the picks of the relocation (rule site)."""
    sites = pd.read_csv(C.WORK / "sites.csv")
    p = C.load_picks()[0]
    return growclust.site_instruments(p[p["station"].isin(sites["station"])])


def epicentral_km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    c = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", choices=["starts", "catalog"], required=True)
    ap.add_argument("--install", required=True, help="folder with install.json of install_growclust3d.sh")
    ap.add_argument("--instrument", choices=["site", "stream"], default="stream")
    ap.add_argument("--events", help="CSV with event_id: only these events; 'gorj': the events of the Gorj box of "
                                     "paper/fig05_relocate.py (14_growclust_compare.gorj_box on catalog.csv)")
    ap.add_argument("--travel-times", choices=["grid", "trace"], default="grid")
    ap.add_argument("--drop-sites", default="", help="comma-separated NET.STA sites without windows")
    ap.add_argument("--tag", help="suffix of the output folder")
    ap.add_argument("--windows", default=str(C.WORK / "growclust"))
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    wdir = Path(args.windows).resolve()      # growclust.run starts Julia in the run folder
    out = wdir / "-".join([args.start, args.instrument] + ([args.tag] if args.tag else []))
    run = out / "run"
    run.mkdir(parents=True, exist_ok=True)
    tic = time.time()

    reg = C.region()
    sites = pd.read_csv(C.WORK / "sites.csv")
    table = qc_table(reg, sites)
    if args.events == "gorj":
        cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str})
        ids = set(cat.loc[importlib.import_module("14_growclust_compare").gorj_box(cat), "event_index"])
    else:
        ids = set(pd.read_csv(args.events, dtype={"event_id": str})["event_id"]) if args.events else None
    ev, sources = input_events(args.start, ids)
    row = dict(zip(ev["event_id"], range(len(ev)), strict=True))

    win = pd.read_csv(wdir / "windows.csv.gz", dtype={"event_id": str})
    data = np.load(wdir / "windows.npy", mmap_mode="r")
    assert len(win) == len(data)
    mine = win["event_id"].isin(row).to_numpy()
    if args.instrument == "site":
        mine = mine & (win["stream"] == win["station"].map(site_instruments())).to_numpy()
    drop = [x for x in args.drop_sites.split(",") if x]
    assert set(drop) <= set(win["station"]), f"unknown sites: {set(drop) - set(win['station'])}"
    mine = mine & ~win["station"].isin(drop).to_numpy()
    windows = win[mine].assign(event=lambda d: d["event_id"].map(row)).reset_index(drop=True)
    windows["component"] = windows["stream"] + "." + windows["component"]   # links within one instrument
    data = np.asarray(data[mine])

    pairs = growclust.event_pairs(ev, reg.proj(), SET.k_nearest, SET.max_km)
    lk = growclust.differential_times(ev["time"].to_numpy(), windows, data, pairs, SET)
    lk["predicted"] = predicted(table, ev, lk)
    ids_ = ev["event_id"].to_numpy()
    lk.assign(event_a=ids_[lk["a"]], event_b=ids_[lk["b"]])[
        ["event_a", "event_b", "station", "phase", "component", "lag", "cc", "dt", "predicted"]].to_csv(
        out / "links.csv.gz", index=False, float_format="%.5f")
    minutes_links = (time.time() - tic) / 60

    # the distance of each link's site from the first event of its pair (GrowClust3D's rms counts the
    # links within delmax), overall and for the Vrancea intermediate-depth events
    s = sites.set_index("station")
    dist = epicentral_km(ev["latitude"].to_numpy()[lk["a"]], ev["longitude"].to_numpy()[lk["a"]],
                         s.loc[lk["station"], "latitude"].to_numpy(), s.loc[lk["station"], "longitude"].to_numpy())
    cls = pd.read_csv(C.WORK / "seeds.csv", dtype={"event_id": str}).set_index("event_id")["depth_class"]
    vi = (cls.reindex(ids_[lk["a"]]) == "vrancea_intermediate").to_numpy()
    far = dist > SET.delmax

    check = {}
    for phase in "PS":
        q = lk[lk["phase"] == phase]
        big = q[q["predicted"].abs() > 0.3]
        check[phase] = {
            "links": len(q),
            "correlation_measured_predicted": round(float(np.corrcoef(q["dt"], q["predicted"])[0, 1]), 3)
            if len(q) > 1 else None,
            "median_abs_measured_minus_predicted_s": round(float(np.median(np.abs(q["dt"] - q["predicted"]))), 4)
            if len(q) else None,
            "predicted_sign_pct_where_abs_predicted_gt_0p3s": round(
                100 * float(np.mean(np.sign(big["dt"]) == np.sign(big["predicted"]))), 1) if len(big) else None,
            "links_abs_predicted_gt_0p3s": len(big)}

    labels = growclust.station_labels(lk["station"].unique())
    grids = C.TABLES / f"nonlinloc_{table.stem}"
    growclust.write_event_list(ev, run / "evlist.txt")
    growclust.write_station_list(sites, labels, run / "stlist.txt")
    growclust.write_xcordat(lk, labels, run / "xcordat.txt")
    if args.travel_times == "grid":
        missing = {k: n for k, n in labels.items() if not (grids / f"{growclust.MODEL}.S.{n}.time.buf").exists()}
        growclust.write_grids(table, missing, reg.center, grids)
        control = growclust.write_control(run, grids, table, reg.center, SET)
    else:
        control = write_trace_control(run, reg, ev, sites, labels)
    install = json.loads((Path(args.install) / "install.json").read_text())
    t_run = time.time()
    growclust.run(control, install, threads=args.threads)
    minutes_run = (time.time() - t_run) / 60

    c = growclust.read_catalog(run / "growclust.cat")
    assert len(c) == len(ev) and (c["row"].to_numpy() == np.arange(len(ev))).all()
    cat = pd.DataFrame({
        "event_id": ids_[c["row"]],
        "time": pd.to_datetime(c["time"], unit="s").dt.strftime("%Y-%m-%dT%H:%M:%S.%f"),
        "latitude": c["latitude"], "longitude": c["longitude"], "depth": c["depth"],
        "magnitude": ev["magnitude"].to_numpy()[c["row"]], "relocated": c["n_branch"] >= 2,
        "cluster": c["cluster"], "cluster_events": c["n_branch"], "n_dt_p": c["n_dt_p"],
        "n_dt_s": c["n_dt_s"], "rms_p": c["rms_p"], "rms_s": c["rms_s"], "boot_h_km": c["boot_h_km"],
        "boot_z_km": c["boot_z_km"], "boot_t_s": c["boot_t_s"]})
    cat[OUT_COLUMNS].to_csv(out / "events.csv", index=False)
    r = cat[cat["relocated"]]
    info = {
        "start": args.start, "instrument": args.instrument, "travel_times": args.travel_times, "tag": args.tag,
        "dropped_sites": drop,
        "events_file": args.events, "events": len(ev),
        "input_sources": sources,
        "windows_of_these_events_any_stream": int(win["event_id"].isin(row).sum()),
        "windows_of_the_instrument": int(mine.sum()),
        "picks_with_a_window_of_the_instrument": int(windows.drop_duplicates(["event", "station", "phase"]).shape[0]),
        "events_with_a_window": int(windows["event"].nunique()),
        "pairs": len(pairs), "pairs_with_links": int(lk.groupby(["a", "b"]).ngroups), "links": len(lk),
        "links_by_phase": lk["phase"].value_counts().to_dict(), "sites_with_links": len(labels),
        "links_from_sites_beyond_delmax_pct": round(100 * float(far.mean()), 1) if len(lk) else None,
        "links_of_vrancea_intermediate_events": int(vi.sum()),
        "links_of_vrancea_intermediate_events_beyond_delmax_pct":
            round(100 * float(far[vi].mean()), 1) if vi.any() else None,
        "check_measured_vs_predicted": check,
        "relocated_in_clusters": len(r), "clusters_of_2_or_more": int(r["cluster"].nunique()),
        "largest_cluster": int(cat["cluster_events"].max()),
        "median_rms_p_s": float(r["rms_p"].median()), "median_rms_s_s": float(r["rms_s"].median()),
        "rms_printed_by_growclust3d": printed_rms((run / "growclust.log").read_text()),
        "median_boot_h_km": float(r["boot_h_km"].median()), "median_boot_z_km": float(r["boot_z_km"].median()),
        "minutes_links": round(minutes_links, 1), "minutes_growclust3d": round(minutes_run, 1),
        "settings": SET.as_dict(), "table": table.name, "grids": str(grids), "install": install,
        "versions": {p: version(p) for p in ("quakeconsensus", "numpy", "pandas", "scipy")}}
    C.write_json(out / "summary.json", info)
    print(json.dumps({k: v for k, v in info.items() if k not in ("settings", "versions", "install")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
