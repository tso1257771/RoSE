"""Location and origin time errors of the released hypocentres, as one standard error.

hypoDD rows (catalogue source hypoDD): hypoDD's own errors of its LSQR solution. hypoDD writes them at its 95 %
level, the standard error times 2.7955 (lsfit_lsqr.f), so they are divided by 2.7955 here. ERH is the mean of the
east and north errors (as quakeconsensus.pipeline.hypodd computes erh from EX and EY), ERZ the depth error, both
from hypodd_events.csv (step 8), and ERT the origin time error from hypodd.reloc.et of step 20 (the same runs,
reproduced byte for byte, with the time error that hypoDD computes but does not write to hypoDD.reloc). hypoDD's
LSQR errors are known to be too small (Waldhauser, 2001), and the selection kept only events whose horizontal error
as hypoDD writes it is 10 km or less.

ADLoc rows (catalogue source ADLoc): ADLoc gives no error, so the error is computed here at ADLoc's final solution
(adloc_catalog.csv, the locations with the fitted station terms), from the picks ADLoc used there (adloc_picks.csv,
inlier_after) and the same travel-time tables (common.Times, checked against their fingerprint). First, the residual
of every used pick is computed again from the tables, the solution and the station terms (station_terms.csv); the
step stops unless it equals ADLoc's stored residual within 0.001 s. Second, the partial derivatives of each travel
time by the east, north and depth coordinates are taken by central differences of 0.1 km. Third, the covariance of
the hypocentre and origin time is s^2 (G^T G)^-1, where G has the three derivatives and a column of ones, one row
per used pick (equal weights, as in ADLoc), and s^2 is the sum of the squared residuals divided by the number of
picks minus four. ERH is the mean of the east and north standard errors, ERZ the depth standard error and ERT the
origin time standard error. For an event whose depth lies at a limit of ADLoc's depth range (within 0.01 km of 0 or
198 km) the depth is not free: the covariance is computed without the depth column (picks minus three) and ERZ is
left empty.

Neither method's errors include the error of the velocity model. This step computes no error for bulletin rows
(source ROMPLUS); 22_all_solutions.py adds the errors that the bulletin itself gives, and it calls the two functions
below with the events of every hypoDD and ADLoc solution, adopted or not.

Writes work/location_errors.csv (event_id, source, the six error columns, n_picks_ADLoc) and
work/location_errors.json (counts, checks, versions). With --catalog IN.csv --out OUT.csv it also writes a copy of
a release catalogue with the six columns appended to each line (the existing columns stay byte-identical; the step
stops unless the catalogue's hypocentres and sources are those of the relocation product).

Usage: 21_location_errors.py [--catalog Enhanced_ROMPLUS_catalog.csv --out new_catalog.csv]
"""
import argparse
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

H = 0.1  # km, central difference step
DEPTH_RANGE = (0.0, 198.0)  # ADLoc's depth range (km)
HYPODD_FACTOR = 2.7955  # hypoDD's errors are the standard errors times this factor (lsfit_lsqr.f)
COLS = ["ERH_hypoDD", "ERZ_hypoDD", "ERT_hypoDD", "ERH_ADLoc", "ERZ_ADLoc", "ERT_ADLoc"]


def hypodd_errors(cat, counts, ids=None):
    """Errors of the hypoDD solutions of the events `ids` (default: the catalogue rows with source hypoDD)."""
    hd = pd.read_csv(C.OUT / "hypodd_events.csv", dtype={"event_id": str}).set_index("event_id")
    groups = pd.read_csv(C.WORK / "hypodd_groups.csv", dtype={"event_id": str}).set_index("event_id")
    hyp = cat.loc[cat.source == "hypoDD", "event_index"] if ids is None else pd.Series(list(ids), dtype=str)
    h = hd.reindex(hyp)
    assert h.relocated.astype(bool).all() and h.erh.notna().all() and h.erz.notna().all(), "a hypoDD row has no error"
    et = []
    for f in sorted((C.WORK / "hypodd_et" / "runs").glob("group_*/run_*/hypodd.reloc.et")):
        g, r = int(f.parent.parent.name.split("_")[1]), int(f.parent.name.split("_")[1])
        x = pd.read_csv(f, sep=r"\s+", names=["hypodd_id", "ET"])
        et.append(x.assign(group=g, run=r))
    assert et, "no hypodd.reloc.et: run 20_hypodd_time_errors.sh"
    et = pd.concat(et, ignore_index=True).set_index(["group", "run", "hypodd_id"]).ET
    assert et.index.is_unique
    key = list(zip(groups.loc[hyp, "group"], groups.loc[hyp, "run"], groups.loc[hyp, "hypodd_id"]))
    ets = pd.to_numeric(et.reindex(key), errors="coerce").to_numpy()
    assert np.isfinite(ets).all(), "a released hypoDD event has no time error"
    counts["hypodd_events"] = len(hyp)
    return pd.DataFrame({"event_id": hyp.to_numpy(), "ERH_hypoDD": h.erh.to_numpy() / HYPODD_FACTOR,
                         "ERZ_hypoDD": h.erz.to_numpy() / HYPODD_FACTOR, "ERT_hypoDD": ets / 1000 / HYPODD_FACTOR})


def adloc_errors(cat, counts, ids=None):
    """Errors of the ADLoc solutions of the events `ids` (default: the catalogue rows with source ADLoc).

    With `ids` given, an event gets no error (empty values, the reason in `no_error`) when it has no used pick, when
    its used picks do not exceed the unknowns, or when G^T G cannot be inverted. Without `ids` each of these stops
    the step, as every released ADLoc location must have its error."""
    released = ids is None
    T = C.Times()
    ad = pd.read_csv(C.OUT / "adloc_catalog.csv", dtype={"event_id": str}).set_index("event_id")
    pk = pd.read_csv(C.OUT / "adloc_picks.csv", dtype={"event_id": str})
    st = pd.read_csv(C.OUT / "station_terms.csv").set_index("station")
    ids = cat.loc[cat.source == "ADLoc", "event_index"].tolist() if released else list(ids)
    pk = pk[pk.event_id.isin(ids) & (pk.inlier_after.astype(str) == "True")]
    rows, worst, rms_diff = [], 0.0, []
    for e, p in pk.groupby("event_id"):
        a = ad.loc[e]
        x0, y0 = T.loc.proj(float(a.longitude), float(a.latitude))
        ista = np.array([T.index[s] for s in p.station], int)
        iph = (p.phase.to_numpy() == "S").astype(int)
        term = np.where(iph == 0, st.reindex(p.station).p.to_numpy(), st.reindex(p.station).s.to_numpy())
        assert np.isfinite(term).all(), f"{e}: a used station has no term"

        def tt(dx=0.0, dy=0.0, dz=0.0):
            ev = np.tile([x0 + dx, y0 + dy, float(a.depth) + dz], (len(p), 1))
            return T.tt(np.arange(len(p)), ista, iph, ev, None, T.loc.eikonal).astype(float)

        r = p.time.to_numpy(float) - (float(a.time) + tt() + term)
        worst = max(worst, float(np.abs(r - p.residual_after.to_numpy(float)).max()))
        rms_diff.append(abs(np.sqrt(np.mean(r ** 2)) - float(a.rms)))
        g = np.c_[(tt(dx=H) - tt(dx=-H)) / (2 * H), (tt(dy=H) - tt(dy=-H)) / (2 * H),
                  (tt(dz=H) - tt(dz=-H)) / (2 * H), np.ones(len(p))]
        at_limit = min(abs(float(a.depth) - DEPTH_RANGE[0]), abs(float(a.depth) - DEPTH_RANGE[1])) <= 0.01
        if at_limit:
            g = g[:, [0, 1, 3]]
        n, k = g.shape
        empty = {"event_id": e, "ERH_ADLoc": np.nan, "ERZ_ADLoc": np.nan, "ERT_ADLoc": np.nan, "n_picks_ADLoc": n,
                 "depth_at_limit": at_limit}
        if n <= k:
            assert not released, f"{e}: a released ADLoc location has {n} used picks for {k} unknowns"
            rows.append({**empty, "no_error": "picks_not_above_unknowns"})
            continue
        s2 = float(np.sum(r ** 2)) / (n - k)
        try:
            se = np.sqrt(np.diag(s2 * np.linalg.inv(g.T @ g)))
        except np.linalg.LinAlgError:
            assert not released, f"{e}: G^T G of a released ADLoc location cannot be inverted"
            rows.append({**empty, "no_error": "singular"})
            continue
        if not np.isfinite(se).all():
            assert not released, f"{e}: a released ADLoc location has an error that is not finite"
            rows.append({**empty, "no_error": "not_finite"})
            continue
        rows.append({"event_id": e, "ERH_ADLoc": (se[0] + se[1]) / 2, "ERZ_ADLoc": np.nan if at_limit else se[2],
                     "ERT_ADLoc": se[-1], "n_picks_ADLoc": n, "depth_at_limit": at_limit, "no_error": ""})
    if worst > 1e-3:
        raise SystemExit(f"recomputed residuals differ from ADLoc's by up to {worst:.4f} s: tables or terms differ")
    out = pd.DataFrame(rows, columns=["event_id", "ERH_ADLoc", "ERZ_ADLoc", "ERT_ADLoc", "n_picks_ADLoc",
                                      "depth_at_limit", "no_error"])
    missing = sorted(set(ids) - set(out.event_id))
    assert released is False or not missing, "an ADLoc event has no used picks"
    if missing:
        out = pd.concat([out, pd.DataFrame({"event_id": missing, "no_error": "no_used_picks",
                                            "depth_at_limit": False})], ignore_index=True)
    counts.update({"adloc_events": len(out), "adloc_largest_residual_difference_s": worst,
                   "adloc_largest_rms_difference_s": float(max(rms_diff, default=0.0)),
                   "adloc_depth_at_limit": int(out.depth_at_limit.astype(bool).sum()),
                   "adloc_no_error": {k: int(v) for k, v in out.no_error.value_counts().items() if k},
                   "table_fingerprint": T.fingerprint["sha1_strided"]})
    return out if not released else out.drop(columns=["depth_at_limit", "no_error"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", type=Path, help="a release catalogue to copy with the error columns")
    ap.add_argument("--out", type=Path, help="where to write that copy")
    args = ap.parse_args()
    t0 = time.time()
    cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str})
    counts = {"events": len(cat), **{f"source_{k}": int(v) for k, v in cat.source.value_counts().items()}}
    err = pd.DataFrame({"event_id": cat.event_index, "source": cat.source})
    err = err.merge(hypodd_errors(cat, counts), on="event_id", how="left")
    err = err.merge(adloc_errors(cat, counts), on="event_id", how="left")
    C.WORK.mkdir(parents=True, exist_ok=True)
    err.to_csv(C.WORK / "location_errors.csv", index=False, float_format="%.5f")
    for c in COLS:
        v = err[c].dropna()
        counts[c] = {"n": int(len(v)), "median": float(v.median()), "p90": float(v.quantile(0.9)), "max": float(v.max())}
    counts["versions"] = {k: version(k) for k in ("adloc", "numpy", "pandas")}
    counts["seconds"] = round(time.time() - t0, 1)

    if args.catalog:
        assert args.out and not args.out.exists(), "--out must be a new file"
        rel = pd.read_csv(args.catalog, dtype={"event_index": str}, keep_default_na=False)
        assert not set(COLS) & set(rel.columns), "the catalogue already has error columns"
        mine = cat.set_index("event_index")
        r = rel.set_index("event_index")
        assert r.index.is_unique and set(r.index) == set(mine.index), "the catalogue has other events"
        for k in ("latitude", "longitude", "depth"):
            d = float(np.abs(pd.to_numeric(r[k]) - mine.loc[r.index, k]).max())
            assert d < 1e-3, f"{k} of the catalogue differs from the relocation product by {d}"
        assert (r.source == mine.loc[r.index, "source"]).all(), "a source differs from the relocation product"
        e = err.set_index("event_id").loc[rel.event_index, COLS]
        # appended to each line as text, so that the existing columns stay byte-identical
        lines = args.catalog.read_text().split("\n")
        assert lines[-1] == "" and len(lines) == len(rel) + 2 and '"' not in lines[0]
        assert [ln.split(",", 1)[0] for ln in lines[1:-1]] == rel.event_index.tolist()
        add = [",".join("" if pd.isna(v) else f"{v:.3f}" for v in row) for row in e.itertuples(index=False)]
        out = [lines[0] + "," + ",".join(COLS)] + [ln + "," + a for ln, a in zip(lines[1:-1], add)]
        args.out.write_text("\n".join(out) + "\n")
        counts["catalog_written"] = str(args.out)
    C.write_json(C.WORK / "location_errors.json", counts)
    print(counts)


if __name__ == "__main__":
    main()
