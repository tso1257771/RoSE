"""Locate every event with ADLoc and station terms (quakeconsensus.pipeline, used unchanged).

Locator: quakeconsensus ADLoc3D on the 203 sites, the velocity grid and the PyKonal tables of 03_tables.py
(checked against their fingerprint), with QuakeConsensus's settings ADLOC_SETTINGS (max_residual_time
1.5 s, min_picks 6, ransac_sample_ratio 0.5, ransac_min_r2 0.5) and MIN_INLIER_RATIO 0.2. The picks have
no probability column, so every pick weighs 0.5 (an event needs at least one P and one S inlier).
Seeds: the bulletin origin (work/seeds.csv); ADLoc starts every event from its epicentre and origin time,
at 5 km depth.

Steps (quakeconsensus.pipeline.station_terms):
  before  relocate_with_terms with all terms zero
  fit     fit_station_terms: ADLoc's 10-round loop, one set of terms from all events
  after   relocate_with_terms with the fitted terms

Usage: 04_adloc.py [--ncpu 20]
Writes adloc_catalog.csv (after), adloc_picks.csv (every input pick with its residual and inlier flag
before and after; empty where the event was not located or the pick not used), station_terms.csv, and
work/adloc_catalog_before.csv, work/station_terms_history.csv, work/adloc.json.
"""
import argparse
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd

import common as C


def phase_counts(pk):
    inl = pk[pk["inlier"].astype(bool)]
    return inl.groupby("event_id")["phase"].agg(n_p_inliers=lambda s: (s == "P").sum(),
                                                n_s_inliers=lambda s: (s == "S").sum())


def quakeconsensus_version() -> dict:
    import quakeconsensus

    src = Path(quakeconsensus.__file__).resolve().parent
    git = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True)
    return {"quakeconsensus": version("quakeconsensus"),
            "quakeconsensus_commit": git.stdout.strip() if git.returncode == 0 else None}


def main():
    from quakeconsensus.pipeline.adloc import ADLOC_SETTINGS, MIN_INLIER_RATIO
    from quakeconsensus.pipeline.station_terms import ROUNDS, fit_station_terms, relocate_with_terms

    ap = argparse.ArgumentParser()
    ap.add_argument("--ncpu", type=int, default=20)
    a = ap.parse_args()

    sites = pd.read_csv(C.WORK / "sites.csv")
    seeds = pd.read_csv(C.WORK / "seeds.csv", dtype={"event_id": str})
    picks = pd.read_csv(C.WORK / "picks_input.csv", dtype={"event_id": str})
    picks = picks[picks["event_id"].isin(seeds["event_id"])].reset_index(drop=True)
    loc, fp = C.locator(ncpu=a.ncpu)

    events = seeds[["event_id", "time", "latitude", "longitude", "depth"]]
    pk_in = picks[["event_id", "station", "phase", "time"]]
    zero = pd.DataFrame({"station": sites["station"], "p": 0.0, "s": 0.0})
    timing = {}

    t0 = time.time()
    ev0, pk0 = relocate_with_terms(events, pk_in, loc, zero)
    timing["before_s"] = round(time.time() - t0, 1)
    print(f"{time.strftime('%F %T')} before: {len(ev0)} of {len(events)} located ({timing['before_s']} s)",
          flush=True)
    t0 = time.time()
    terms, history = fit_station_terms(events, pk_in, loc, rounds=ROUNDS)
    timing["fit_s"] = round(time.time() - t0, 1)
    print(f"{time.strftime('%F %T')} fit: {ROUNDS} rounds\n{history.round(4).to_string()}", flush=True)
    t0 = time.time()
    ev1, pk1 = relocate_with_terms(events, pk_in, loc, terms)
    timing["after_s"] = round(time.time() - t0, 1)
    print(f"{time.strftime('%F %T')} after: {len(ev1)} of {len(events)} located ({timing['after_s']} s)",
          flush=True)

    for ev, pk, path in ((ev0, pk0, C.WORK / "adloc_catalog_before.csv"), (ev1, pk1, C.OUT / "adloc_catalog.csv")):
        ev = ev.merge(phase_counts(pk), left_on="event_id", right_index=True, how="left")
        ev.insert(1, "time_iso", C.iso(ev["time"]))
        ev.to_csv(path, index=False, float_format="%.6f")
    key = ["event_id", "station", "phase"]
    res = picks.merge(pk0[key + ["residual", "inlier"]].rename(
        columns={"residual": "residual_before", "inlier": "inlier_before"}), on=key, how="left")
    res = res.merge(pk1[key + ["residual", "inlier"]].rename(
        columns={"residual": "residual_after", "inlier": "inlier_after"}), on=key, how="left")
    assert len(res) == len(picks)
    res.insert(4, "time_iso", C.iso(res["time"]))
    res.to_csv(C.OUT / "adloc_picks.csv", index=False, float_format="%.4f")
    terms.to_csv(C.OUT / "station_terms.csv", index=False, float_format="%.4f")
    history.to_csv(C.WORK / "station_terms_history.csv", index=False, float_format="%.5f")

    C.write_json(C.WORK / "adloc.json", {
        "table_fingerprint": fp, "n_events": len(events), "n_picks": len(picks), "n_sites": len(sites),
        "located_before": len(ev0), "located_after": len(ev1), "ncpu": a.ncpu,
        "settings": {**ADLOC_SETTINGS, "min_inlier_ratio": MIN_INLIER_RATIO, "rounds": ROUNDS,
                     "pick_weight": "0.5 for every pick (no probability column)",
                     "start": "seed epicentre and origin time, 5 km depth"},
        "region": C.region().as_dict(), "timing": timing,
        "versions": {**quakeconsensus_version(),
                     **{p: version(p) for p in ("adloc", "numpy", "pandas", "scipy", "pyproj", "numba")}}})
    print(C.read_json(C.WORK / "adloc.json"))


if __name__ == "__main__":
    main()
