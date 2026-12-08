"""Waveform windows for the cross correlation of GrowClust3D (13_growclust.py), cut from the release.

The rules are those of quakeconsensus.pipeline.growclust (its Settings, used unchanged): a P window comes
from the vertical component and an S window from each horizontal component, or from the vertical one when
both horizontals are absent; the record is demeaned and filtered from 2 to 15 Hz (obspy bandpass,
4 corners, zero phase), and the window starts 0.3 s before the pick and lasts 3 s; a window closer than 5 s
to the end of the record is not cut.

Differences from growclust.cut_windows, which reads 100 Hz day records:
- The release holds one event trace per event and stream (about 2 min at 100 Hz), so each window is cut
  from an event trace, and the 5 s rule applies to the ends of that trace. A component that is all zero or
  not finite in the trace counts as absent.
- Windows are cut from every stream of the pick's site that has a trace of the event (column stream).
  growclust takes every window of a site from one instrument; 13_growclust.py chooses it, per site or per
  site and year, because the instruments of some sites changed during the 11 years of the catalogue.

Picks: those of the relocation (common.load_picks at the sites of work/sites.csv, one per event, site and
phase, final_arrival). A pick whose event has no trace at its site gets no window.

Usage: 12_growclust_windows.py [--events FILE] [--dir DIR] [--workers N]
  --events   CSV with event_id: cut only the windows of these events (for a test run)
  --dir      output folder (default work/growclust)
Writes DIR/windows.csv.gz (event_id, station, stream, phase, component, start: epoch s of the first
sample), DIR/windows.npy (float32, one row of 300 samples per window), and DIR/windows.json (settings,
counts, versions).
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from quakeconsensus.pipeline import growclust

import common as C

OUT = C.WORK / "growclust"
SET = growclust.DEFAULT
COMP = "ZNE"   # trace_component_order of every release trace
SR = 100.0     # sampling rate of every release trace


def stream_ids(md: pd.DataFrame) -> pd.Series:
    loc = md["station_location_code"].fillna("")
    return md["station_network_code"] + "." + md["station_code"] + "." + loc + "." + md["station_channel"]


def cut_file(args):
    """Windows of one waveform file: (pick row, stream, component, start, samples) tuples and counts."""
    import h5py
    from obspy.signal.filter import bandpass

    path, traces, s = args
    out, n = [], {"traces": 0, "dead_components": 0, "windows_at_edge": 0}
    npts, edge = int(round(s["length"] * SR)), int(round(s["edge_s"] * SR))
    with h5py.File(path, "r") as f:
        for tr in traces:
            if "$" in tr["trace_name"]:                     # SeisBench bucket: bucketN$i,:3,:npts
                bucket, rest = tr["trace_name"].split("$")
                data = f["data"][bucket][int(rest.split(",")[0]), :, :tr["npts"]]
            else:                                           # a trace stored on its own, (3, npts)
                data = f["data"][tr["trace_name"]][:, :tr["npts"]]
            data = np.asarray(data, dtype=np.float64)
            assert data.shape == (3, tr["npts"]), tr["trace_name"]
            n["traces"] += 1
            live = {c: bool(np.isfinite(data[i]).all() and np.any(data[i] != 0)) for i, c in enumerate(COMP)}
            n["dead_components"] += sum(not v for v in live.values())
            horizontal = [c for c in "NE" if live[c]]
            want = {"P": ["Z"] if live["Z"] else [], "S": horizontal or (["Z"] if live["Z"] else [])}
            filtered = {}
            for row, phase, start in tr["requests"]:
                for comp in want[phase]:
                    if comp not in filtered:
                        x = data[COMP.index(comp)]
                        filtered[comp] = bandpass(x - x.mean(), s["lowcut"], s["highcut"], SR,
                                                  corners=s["corners"], zerophase=True)
                    x = filtered[comp]
                    i0 = int(round((start - tr["t0"]) * SR))
                    if i0 - edge >= 0 and i0 + npts + edge <= len(x):
                        out.append((row, tr["stream"], comp, tr["t0"] + i0 / SR,
                                    x[i0:i0 + npts].astype(np.float32)))
                    else:
                        n["windows_at_edge"] += 1
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", help="CSV with event_id: only these events")
    ap.add_argument("--dir", default=str(OUT), help="output folder")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)

    sites = pd.read_csv(C.WORK / "sites.csv")
    picks = C.load_picks()[0]
    picks = picks[picks["station"].isin(sites["station"])].reset_index(drop=True)
    if args.events:
        keep = set(pd.read_csv(args.events, dtype={"event_id": str})["event_id"])
        picks = picks[picks["event_id"].isin(keep)].reset_index(drop=True)

    cols = ["trace_name", "source_id", "station_network_code", "station_code", "station_location_code",
            "station_channel", "trace_start_time", "trace_npts", "trace_chunk", "trace_component_order",
            "trace_sampling_rate_hz"]
    files = sorted((C.RELEASE / "rose").glob("metadata[0-9]*.csv"))
    md = pd.concat([pd.read_csv(f, usecols=cols, dtype=str) for f in files], ignore_index=True)
    assert (md["trace_component_order"] == COMP).all() and (md["trace_sampling_rate_hz"].astype(float) == SR).all()
    md["stream"] = stream_ids(md)
    md = md[md["station_code"].isin(set(sites["station"]))]
    req = picks.drop(columns="station_id").reset_index().merge(
        md, left_on=["event_id", "station"], right_on=["source_id", "station_code"], how="left")
    no_trace = req.drop_duplicates("index")["trace_name"].isna()      # one row per pick
    req = req[req["trace_name"].notna()].copy()
    req["start"] = req["time"] - SET.prepick
    t0 = pd.to_datetime(req["trace_start_time"], utc=True, format="ISO8601")    # with Z up to data version 7, without from 8
    req["t0"] = ((t0 - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(float)

    tasks = []
    for chunk, g in req.groupby("trace_chunk"):
        traces = [{"trace_name": tn, "npts": int(gg["trace_npts"].iat[0]), "t0": float(gg["t0"].iat[0]),
                   "stream": gg["stream"].iat[0],
                   "requests": list(zip(gg["index"], gg["phase"], gg["start"], strict=True))}
                  for tn, gg in g.groupby("trace_name")]
        tasks.append((str(C.RELEASE / "rose" / f"waveforms{chunk}.hdf5"), traces, SET.as_dict()))
    parts, counts = [], {"traces": 0, "dead_components": 0, "windows_at_edge": 0}
    with ProcessPoolExecutor(min(args.workers, max(len(tasks), 1)), mp_context=get_context("spawn")) as pool:
        for part, n in pool.map(cut_file, tasks, chunksize=1):
            parts.extend(part)
            counts = {k: counts[k] + n[k] for k in counts}
    parts.sort(key=lambda p: (p[0], p[1], p[2]))
    rows = np.array([p[0] for p in parts], dtype=int)
    win = pd.DataFrame({"event_id": picks["event_id"].to_numpy()[rows], "station": picks["station"].to_numpy()[rows],
                        "stream": [p[1] for p in parts], "phase": picks["phase"].to_numpy()[rows],
                        "component": [p[2] for p in parts], "start": [p[3] for p in parts]})
    data = (np.stack([p[4] for p in parts]) if parts
            else np.zeros((0, int(round(SET.length * SR))), np.float32))
    win.to_csv(out / "windows.csv.gz", index=False, float_format="%.4f")
    np.save(out / "windows.npy", data)
    got = win.drop_duplicates(["event_id", "station", "phase"])
    info = {"settings": SET.as_dict(), "events_file": args.events, "events": int(picks["event_id"].nunique()),
            "picks": len(picks), "picks_without_trace_at_their_site": int(no_trace.sum()),
            "picks_with_a_window": len(got), "windows": len(win),
            "streams_per_pick_with_a_window": win.groupby(["event_id", "station", "phase"])["stream"].nunique()
            .value_counts().sort_index().to_dict(),
            "windows_by_phase_component": {f"{k[0]}{k[1]}": int(v) for k, v in
                                           win.groupby(["phase", "component"]).size().items()},
            "counts": counts, "release": str(C.RELEASE),
            "picks_sha256": C.sha256(C.PICKS),
            "versions": {p: version(p) for p in ("quakeconsensus", "numpy", "pandas", "obspy", "h5py")}}
    C.write_json(out / "windows.json", info)
    print(json.dumps({k: v for k, v in info.items() if k not in ("settings", "versions")}, indent=1, default=str))


if __name__ == "__main__":
    main()
