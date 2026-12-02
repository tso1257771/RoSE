"""Double-difference relocation with hypoDD 2.1b from the starts of 07_starts.py.

quakeconsensus.pipeline.hypodd.relocate is used unchanged, with its settings (see that module): events
deeper than 1.1 km with rms < 2 s and at least 6 inlier picks, and at least 20 km inside the outer nodes of
the model, enter; k-means groups of about 700 events; ph2dt pairs within 50 km; catalogue P and S
differential times, LSQR, two sets of five iterations, the SIMUL pseudo-bending ray tracer (IMOD 9). An
event keeps its start when hypoDD does not relocate it, when hypoDD's horizontal error exceeds 10 km, or
when hypoDD puts it shallower than 1 km. The gate columns rms and n_inliers are those of the ADLoc solution
each start comes from; bulletin starts have none, so they do not enter hypoDD and keep their origin.
Every pick of an event enters (inliers and outliers of ADLoc, adloc_picks.csv) at its observed time with
weight 1. The station terms are not applied: one term per site and phase cancels in the differential time
of two events at that site.

Model: work/hypodd/vel3d.mod (06_hypodd_model.py). Programs: ROSE_HYPODD_BIN (05_build_hypodd.sh).
Writes hypodd_events.csv (relocate's catalogue: every event, hypoDD's time, latitude, longitude, depth, rms,
erh, erz where relocated, and `relocated`), work/hypodd_groups.csv (event_id, hypodd_id, group, run of every
event that entered, read back from the run folders), work/hypodd_counts.json, work/hypodd.json and
work/hypodd/runs/ (hypoDD's own files of every run).
"""
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from quakeconsensus.pipeline import hypodd

import common as C

MODEL = C.WORK / "hypodd" / "vel3d.mod"
RUNS = C.WORK / "hypodd" / "runs"
EXE = Path(os.environ.get("ROSE_HYPODD_BIN", C.WORK / "hypodd_bin"))


def inside_model(events, origin):
    """relocate's model-extent test (the lines after its gate), for the read-back of the groups."""
    extent = hypodd._model_extent(MODEL)
    km_lat, km_lon = 110.57, 111.32 * math.cos(math.radians(origin[0]))
    dx = (events.longitude - origin[1]) * km_lon
    dy = (events.latitude - origin[0]) * km_lat
    return (dx.between(extent["x"][0] + 20, extent["x"][1] - 20)
            & dy.between(extent["y"][0] + 20, extent["y"][1] - 20)
            & events.depth.between(max(0.0, extent["z"][0]), extent["z"][1] - 20))


def groups_from_runs(runs: Path, events: pd.DataFrame) -> pd.DataFrame:
    """The run of each event that entered hypoDD. relocate numbers the events that enter (hypodd_id 1, 2,
    ...) after sorting them by longitude, latitude and depth; the same numbering is rebuilt here and checked
    against the header line of every event in each run's phase file (latitude and longitude within 1e-4
    degree, as written there with 4 decimals)."""
    gated = (events.query(hypodd.GATE).sort_values(["longitude", "latitude", "depth"]).reset_index(drop=True))
    gated["hypodd_id"] = np.arange(1, len(gated) + 1)
    rows = []
    for pha in sorted(runs.glob("group_*/run_*/hypodd.pha")):
        g, r = (int(re.search(rf"{k}_(\d+)", str(pha)).group(1)) for k in ("group", "run"))
        for line in pha.read_text().splitlines():
            if line.startswith("#"):
                f = line.split()
                rows.append({"hypodd_id": int(f[-1]), "lat": float(f[7]), "lon": float(f[8]), "group": g, "run": r})
    got = pd.DataFrame(rows, columns=["hypodd_id", "lat", "lon", "group", "run"])
    m = got.merge(gated[["hypodd_id", "event_id", "latitude", "longitude"]], on="hypodd_id", how="left")
    ok = ((m["lat"] - m["latitude"]).abs() <= 1e-4) & ((m["lon"] - m["longitude"]).abs() <= 1e-4)
    assert m["hypodd_id"].is_unique and ok.all(), f"groups: {int((~ok).sum())} ids do not match"
    return m[["event_id", "hypodd_id", "group", "run"]]


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    model = C.read_json(C.WORK / "hypodd_model.json")
    origin = tuple(model["origin_lat_lon"])
    s = pd.read_csv(C.WORK / "starts.csv", dtype={"event_id": str})
    events = pd.DataFrame({"event_id": s.event_id,
                           "time": pd.to_datetime(s.time, unit="s").dt.strftime("%Y-%m-%dT%H:%M:%S.%f"),
                           "latitude": s.latitude, "longitude": s.longitude, "depth": s.depth,
                           "rms": s.rms, "n_inliers": s.n_inliers, "start": s.start})
    pk = pd.read_csv(C.OUT / "adloc_picks.csv", dtype={"event_id": str})
    picks = pk[pk["event_id"].isin(events["event_id"])][["event_id", "station", "phase", "time_iso"]]
    picks = picks.rename(columns={"time_iso": "time"}).reset_index(drop=True)
    st = pd.read_csv(C.WORK / "sites.csv")
    stations = pd.DataFrame({"station_code": st["station"], "latitude": st["latitude"],
                             "longitude": st["longitude"], "elevation": st["elevation"]})
    hypodd.station_labels(picks)          # raises unless the codes are unique and at most 7 characters

    tic = time.time()
    catalog, counts = hypodd.relocate(events, picks, stations, MODEL, origin, RUNS, EXE)
    catalog.to_csv(C.OUT / "hypodd_events.csv", index=False)
    C.write_json(C.WORK / "hypodd_counts.json", counts)
    gate = events.eval(hypodd.GATE).fillna(False).astype(bool)
    entered = events[gate & inside_model(events, origin)]
    groups_from_runs(RUNS, entered).to_csv(C.WORK / "hypodd_groups.csv", index=False)
    C.write_json(C.WORK / "hypodd.json", {
        "starts_sha256": C.sha256(C.WORK / "starts.csv"), "picks_sha256": C.sha256(C.OUT / "adloc_picks.csv"),
        "model_sha256": model["file_sha256"], "origin": origin, "starts_by_kind": events.start.value_counts().to_dict(),
        "gate_by_start": events[gate].start.value_counts().to_dict(), "gate": hypodd.GATE,
        "group_size": hypodd.GROUP_SIZE, "max_erh_km": hypodd.MAX_ERH_KM, "min_depth_km": hypodd.MIN_DEPTH_KM,
        "ph2dt_inp": hypodd.PH2DT_INP, "sets": list(hypodd.SETS), "ray": hypodd.RAY,
        "build": C.read_json(C.WORK / "hypodd_build.json"), "n_events": len(events),
        "n_gate_and_inside": int(len(entered)), "n_picks": len(picks), "counts": counts,
        "seconds": round(time.time() - tic)})
    print(counts, f"{round(time.time() - tic)} s")


if __name__ == "__main__":
    main()
