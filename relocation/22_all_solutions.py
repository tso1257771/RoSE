"""Every hypocentre solution of each event, with its own errors, in a copy of a release event table.

The event table of data version 7 gives the final hypocentre (time, latitude, longitude, depth, source), the bulletin
origin (raw_*), and the errors of the final location where it is a hypoDD or an ADLoc location. This step keeps
those 26 columns and adds the other solutions, each with the errors of its own method (40 of the 41 columns
of data version 8, step 25 adds depth_at_limit_ADLoc):

  hypoDD    the events that hypoDD relocated (hypodd_events.csv, relocated), including the crustal results that the
            release replaced by the bulletin origin (09_product.py). An event that hypoDD dropped, or that did not
            enter hypoDD, has none. Columns time_hypoDD, latitude_hypoDD, longitude_hypoDD, depth_hypoDD, and
            ERH_hypoDD, ERZ_hypoDD, ERT_hypoDD now for every one of them (hypodd_errors of 21_location_errors.py:
            one standard error).
  ADLoc     the events that ADLoc located (adloc_catalog.csv, the solution with the station terms), including those
            whose ADLoc location the release did not adopt. Columns time_ADLoc, latitude_ADLoc, longitude_ADLoc,
            depth_ADLoc, and ERH_ADLoc, ERZ_ADLoc, ERT_ADLoc for every one of them (adloc_errors of step 21: one
            standard error of the linearized problem; ERZ empty where the depth is at a limit of ADLoc's range; all
            three empty, with the reason in work/all_solutions_errors.csv, where the used picks do not exceed the
            unknowns or G^T G cannot be inverted).
  bulletin  raw_time_err (s), raw_smaj, raw_smin (km), raw_az (degrees), raw_depth_err (km), raw_rms (s): the
            origin time error, the semi-axes and azimuth of the error ellipse, the depth error and the rms that the
            NIEP bulletin gives for the origin in raw_*, copied as text without conversion. The bulletin does not
            state their confidence level. They come from a local file (--bulletin-errors) with event_index, these
            six columns, and the bulletin's own bulletin_date, bulletin_time, bulletin_lat, bulletin_lon and
            bulletin_depth, which must equal raw_*.

Formats are those of the final columns (09_product.py): time ISO to the microsecond, latitude and longitude with 6
decimals, depth with 3 (km); errors with 3 decimals (km, s) as in step 21.

The step stops unless: the input has the 26 columns of data version 7 and the events and sources of the relocation
product; the first 20 columns of every line stay byte-identical; every error cell that the input fills keeps its
text; where source is hypoDD (ADLoc), the four hypoDD (ADLoc) columns equal the final columns as text; the bulletin
texts equal raw_* (time within 0.005 s, coordinates and depth as numbers); raw_depth_err is 0 exactly where
raw_depth_fixed is 1.

Writes --out, work/all_solutions_errors.csv (event_id, the six error columns, n_picks_ADLoc,
depth_at_limit_ADLoc, no_error_ADLoc) and work/all_solutions.json (counts, checks, medians).

Usage: 22_all_solutions.py --catalog Enhanced_ROMPLUS_catalog.csv --bulletin-errors FILE --out NEW.csv
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LE = _load("location_errors", "21_location_errors.py")
PR = _load("product", "09_product.py")

ERR = LE.COLS
HYP = ["time_hypoDD", "latitude_hypoDD", "longitude_hypoDD", "depth_hypoDD"]
ADL = ["time_ADLoc", "latitude_ADLoc", "longitude_ADLoc", "depth_ADLoc"]
BUL = ["raw_time_err", "raw_smaj", "raw_smin", "raw_az", "raw_depth_err", "raw_rms"]


def f3(v):
    return "" if pd.isna(v) else f"{v:.3f}"


def location_text(index, t, lat, lon, dep, cols):
    return pd.DataFrame({cols[0]: PR.iso_us(np.asarray(t, float)), cols[1]: [f"{v:.6f}" for v in lat],
                         cols[2]: [f"{v:.6f}" for v in lon], cols[3]: [f"{v:.3f}" for v in dep]}, index=index)


def stats(v):
    v = pd.Series(v, dtype=float).dropna()
    return {"n": int(len(v)), "median": round(float(v.median()), 3) if len(v) else None,
            "p90": round(float(v.quantile(0.9)), 3) if len(v) else None,
            "max": round(float(v.max()), 3) if len(v) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", type=Path, required=True, help="release event table with the 26 columns of version 7")
    ap.add_argument("--bulletin-errors", type=Path, required=True, help="local CSV of the bulletin errors")
    ap.add_argument("--out", type=Path, required=True, help="the new event table (a new file)")
    a = ap.parse_args()
    assert not a.out.exists(), "--out must be a new file"
    t0 = time.time()
    cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str})
    rel = pd.read_csv(a.catalog, dtype=str, keep_default_na=False)
    assert len(rel.columns) == 26 and list(rel.columns[20:]) == ERR, "the input is not an event table of version 7"
    r = rel.set_index("event_index")
    assert r.index.is_unique and set(r.index) == set(cat.event_index), "the input has other events"
    assert (r.source == cat.set_index("event_index").source.reindex(r.index)).all(), "a source differs"
    counts = {"events": len(rel), **{f"source_{k}": int(v) for k, v in rel.source.value_counts().items()}}

    # hypoDD: every relocated event
    hd = pd.read_csv(C.OUT / "hypodd_events.csv", dtype={"event_id": str})
    hd = hd[hd.relocated.astype(bool)].set_index("event_id")
    ht = pd.to_datetime(hd.time, format="ISO8601", utc=True).dt.tz_localize(None)
    hsec = ((ht - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(float)
    H = location_text(hd.index, hsec, hd.latitude, hd.longitude, hd.depth, HYP)
    he = LE.hypodd_errors(cat, counts, ids=hd.index).set_index("event_id")

    # ADLoc: every located event
    ad = pd.read_csv(C.OUT / "adloc_catalog.csv", dtype={"event_id": str}).set_index("event_id")
    assert ad.index.is_unique and ad[["time", "latitude", "longitude", "depth"]].notna().all().all()
    A = location_text(ad.index, ad.time, ad.latitude, ad.longitude, ad.depth, ADL)
    ae = LE.adloc_errors(cat, counts, ids=ad.index.tolist()).set_index("event_id")

    # bulletin errors, after the bulletin origin is checked against raw_*
    b = pd.read_csv(a.bulletin_errors, dtype=str, keep_default_na=False).set_index("event_index")
    assert b.index.is_unique and set(r.index) <= set(b.index), "an event has no bulletin row"
    b = b.loc[r.index]
    bt = pd.to_datetime(b.bulletin_date.str.replace("/", "-") + "T" + b.bulletin_time, format="ISO8601")
    rt = pd.to_datetime(r.raw_time, format="ISO8601")
    dt = float((bt - rt).abs().dt.total_seconds().max())
    assert dt <= 0.005, f"a bulletin time differs from raw_time by {dt} s"
    for bc, rc in (("bulletin_lat", "raw_lat"), ("bulletin_lon", "raw_lon"), ("bulletin_depth", "raw_depth")):
        d = float((pd.to_numeric(b[bc]) - pd.to_numeric(r[rc])).abs().max())
        assert d < 1e-9, f"{bc} differs from {rc} by {d}"
    zero = pd.to_numeric(b.raw_depth_err) == 0
    assert (zero == (r.raw_depth_fixed == "1")).all(), "raw_depth_err = 0 and raw_depth_fixed = 1 differ"
    counts["bulletin"] = {"largest_time_difference_s": dt, "depth_error_zero": int(zero.sum())}

    # the new table, line by line, so that the first 20 columns stay byte-identical
    text = a.catalog.read_text()
    lines = text.split("\n")
    assert lines[-1] == "" and len(lines) == len(rel) + 2 and '"' not in text
    out = [lines[0] + "," + ",".join(HYP + ADL + BUL)]
    kept = filled = 0
    same = {"hypoDD": [0, 0], "ADLoc": [0, 0]}
    for ln in lines[1:-1]:
        f = ln.split(",")
        e = f[0]
        assert len(f) == 26
        new = ([f3(he.at[e, c]) if e in he.index else "" for c in ERR[:3]]
               + [f3(ae.at[e, c]) if e in ae.index else "" for c in ERR[3:]])
        for old, nv in zip(f[20:], new):
            assert old == "" or old == nv, f"{e}: an error cell of the input changes ({old} -> {nv})"
            kept += old != ""
            filled += old == "" and nv != ""
        hyp = H.loc[e].tolist() if e in H.index else [""] * 4
        adl = A.loc[e].tolist() if e in A.index else [""] * 4
        if f[5] in same:
            sol = hyp if f[5] == "hypoDD" else adl
            same[f[5]][0] += 1
            same[f[5]][1] += sol == f[1:5]
        out.append(",".join(f[:20] + new + hyp + adl + b.loc[e, BUL].tolist()))
    for s, (n, ok) in same.items():
        assert n == ok, f"{n - ok} rows with source {s}: the {s} columns differ from the final columns"
    a.out.write_text("\n".join(out) + "\n")
    new_rows = [ln.split(",") for ln in out[1:]]
    assert all(x[:20] == y.split(",")[:20] for x, y in zip(new_rows, lines[1:-1]))

    err = he[ERR[:3]].join(ae[ERR[3:] + ["n_picks_ADLoc", "depth_at_limit", "no_error"]], how="outer")
    err = err.rename(columns={"depth_at_limit": "depth_at_limit_ADLoc", "no_error": "no_error_ADLoc"})
    err.index.name = "event_id"
    err.to_csv(C.WORK / "all_solutions_errors.csv", float_format="%.5f")

    src = r.source
    adopted = {"hypoDD": set(src.index[src == "hypoDD"]), "ADLoc": set(src.index[src == "ADLoc"])}
    med = {}
    for c in ERR:
        m = c.split("_")[1]
        e = he if m == "hypoDD" else ae
        isad = e.index.isin(list(adopted[m]))
        med[c] = {"adopted": stats(e.loc[isad, c]), "not_adopted": stats(e.loc[~isad, c])}
    counts.update({
        "columns": len(out[0].split(",")), "hypodd_solutions": len(H), "adloc_solutions": len(A),
        "error_cells_kept": kept, "error_cells_filled": filled,
        "final_equals_solution": {s: v[0] for s, v in same.items()},
        "non_empty": {c: int(sum(1 for x in new_rows if x[i] != ""))
                      for i, c in enumerate(out[0].split(",")) if i >= 20},
        "errors": med, "seconds": round(time.time() - t0, 1), "written": str(a.out)})
    C.write_json(C.WORK / "all_solutions.json", counts)
    print(counts)


if __name__ == "__main__":
    main()
