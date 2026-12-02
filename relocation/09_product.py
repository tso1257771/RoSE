"""The relocated catalogue, with the columns of the release catalogue.

Hypocentre of each event: hypoDD's location where hypoDD relocated it (08_hypodd.py), otherwise its start
(07_starts.py). Then hypoDD results of the crustal classes (other_crustal, vrancea_crustal) whose depth is
10 km or more from raw_depth, or 1.1 km or shallower, take the bulletin origin (raw_*); Vrancea intermediate
hypoDD results keep hypoDD's location. source: hypoDD, ADLoc, or ROMPLUS (the bulletin origin, labelled as
the release labels it).

Columns, in the order of the release catalogue:
  event_index, time, latitude, longitude, depth, source   the new hypocentre
  raw_time, raw_lat, raw_lon, raw_depth                    copied (the bulletin origin)
  raw_depth_fixed                                          1 when the NIEP bulletin gives the depth with error
                                                           0.0 (fixed by the analyst), else 0: copied from the
                                                           input catalogue when it has the column, else read
                                                           from --fixed-flag (event_index, raw_depth_fixed)
  Nsta, Npha, gap, TRes_MAE, TRes_MAD                      recomputed as the release build does: Nsta and Npha
                                                           from every pick of the event, gap from its stations
                                                           at the new epicentre (release positions, and
                                                           stations_extra.csv for the 3 codes without
                                                           waveforms), TRes_MAE the mean and TRes_MAD the
                                                           median of |TRes|
  ML_ROMPLUS, Mw_ROMPLUS, ML_NIEP, Mw_NIEP                  copied (bulletin values)
TRes = final_arrival - (origin time + travel time) on the tables of the location, without station terms.
Picks at stations outside the 203 sites, and rows whose station code differs from the STA of their stream,
have no TRes and are left out of TRes_MAE and TRes_MAD; an event with no TRes left has them empty.
Times are written to the microsecond, rounded, so a bulletin origin keeps the text of raw_time.

The pick table picks.csv has the columns of the release pick table, and station_term after TRes. The
columns that depend on the hypocentre are recomputed from the new one: theo_arrival (origin time + travel
time on the tables; empty where TRes is empty), TRes, and back_azimuth, epi_dist, hyp_dist (obspy
gps2dist_azimuth from the epicentre to the station of the `station` code, and
hyp_dist = sqrt(epi_dist^2 + (depth + elevation)^2), as the release build computes them). station_term (s)
is the ADLoc term of the site and phase (station_terms.csv), where TRes is given: ADLoc subtracts it from the
observed arrival, so TRes - station_term is the residual with the term. The other columns are copied.

Usage: 09_product.py [--fixed-flag FILE]
Writes catalog.csv, picks.csv, catalog_details.csv (per event: source, start, rule columns, hypoDD's errors
and rms, ADLoc's rms and inlier count) and work/product.json.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth

import common as C


def azimuthal_gap(event_lat, event_lon, station_lats, station_lons):
    """Largest azimuthal gap (degrees) of the stations seen from the event (as the release build)."""
    lat1, lon1 = np.radians(event_lat), np.radians(event_lon)
    lat2, lon2 = np.radians(station_lats), np.radians(station_lons)
    d_lon = lon2 - lon1
    y = np.sin(d_lon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(d_lon)
    azimuths = np.sort((np.degrees(np.arctan2(y, x)) + 360) % 360)
    if len(azimuths) < 2:
        return 360.0
    return float(np.max(np.append(np.diff(azimuths), 360.0 - (azimuths[-1] - azimuths[0]))))


def iso_us(t) -> np.ndarray:
    """ISO text of epoch seconds, rounded to the microsecond (empty where t is not finite)."""
    t = np.asarray(t, float)
    ok = np.isfinite(t)
    us = np.round(np.where(ok, t, 0.0) * 1e6).astype("int64")
    return np.where(ok, pd.to_datetime(us, unit="us").strftime("%Y-%m-%dT%H:%M:%S.%f"), "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed-flag", default=None, help="CSV with event_index and raw_depth_fixed (0/1)")
    a = ap.parse_args()
    if a.fixed_flag and not Path(a.fixed_flag).is_file():
        raise SystemExit(f"--fixed-flag: no such file {a.fixed_flag}")

    cat = pd.read_csv(C.CATALOG, dtype=str, keep_default_na=False)
    starts = pd.read_csv(C.WORK / "starts.csv", dtype={"event_id": str}).set_index("event_id")
    dd = pd.read_csv(C.OUT / "hypodd_events.csv", dtype={"event_id": str}).set_index("event_id")
    dd = dd[dd.relocated.astype(bool)]
    dd_t = pd.to_datetime(dd.time, format="ISO8601", utc=True).dt.tz_localize(None)
    dd = dd.assign(time=((dd_t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(float))

    h = starts[["time", "latitude", "longitude", "depth", "start"]].copy()
    h["source"] = h.start
    for c in ("time", "latitude", "longitude", "depth"):
        h.loc[dd.index, c] = dd[c]
    h.loc[dd.index, "source"] = "hypoDD"
    h = h.reindex(cat.event_index)
    assert h.time.notna().all()

    # crustal hypoDD results outside the depth parts of the start rule -> the bulletin origin
    raw = cat.set_index("event_index")
    rd = pd.to_numeric(raw.raw_depth).reindex(h.index)
    zr = h.depth.astype(float).round(3)
    cls = starts.depth_class.reindex(h.index)
    reverted = ((h.source == "hypoDD") & cls.isin(["other_crustal", "vrancea_crustal"])
                & (((zr - rd).abs() >= 10) | (zr <= 1.1)))
    ids = h.index[reverted]
    h.loc[ids, "time"] = C.epoch(raw.raw_time.reindex(ids))
    for c, rc in (("latitude", "raw_lat"), ("longitude", "raw_lon"), ("depth", "raw_depth")):
        h.loc[ids, c] = pd.to_numeric(raw[rc].reindex(ids)).to_numpy(float)
    h.loc[ids, "source"] = "ROMPLUS"

    # TRes of every pick on the tables of the location
    pk_in = pd.read_csv(C.PICKS, dtype=str, keep_default_na=False)
    pk = pk_in[["event_index", "station_id", "station", "phase_hint", "final_arrival"]].copy()
    pk["t"] = C.epoch(pk.final_arrival)
    sites = set(pd.read_csv(C.WORK / "sites.csv").station.astype(str))
    alias = (pk.station != pk.station_id.str.split(".").str[1]).to_numpy()
    on = pk.station.isin(sites).to_numpy() & ~alias
    e = h.loc[pk.event_index[on]]
    times = C.Times()
    tt = times(e.latitude.to_numpy(float), e.longitude.to_numpy(float), e.depth.to_numpy(float),
               pk.station[on].to_numpy(), pk.phase_hint[on].str.upper().to_numpy())
    pk["TRes"] = np.nan
    pk.loc[on, "TRes"] = pk.t[on].to_numpy() - e.time.to_numpy(float) - tt
    pk["theo"] = np.nan
    pk.loc[on, "theo"] = e.time.to_numpy(float) + tt

    st = pd.concat([C.release_stations(), pd.read_csv(C.STATIONS_EXTRA, comment="#")], ignore_index=True)
    assert st.station.is_unique
    st = st.set_index("station")
    missing = sorted(set(pk.station) - set(st.index))
    assert not missing, f"stations without a position: {missing}"

    # the pick table with the columns that depend on the hypocentre recomputed
    pairs = pk[["event_index", "station"]].drop_duplicates().reset_index(drop=True)
    pe, ps = h.loc[pairs.event_index], st.loc[pairs.station]
    geo = [gps2dist_azimuth(float(a), float(b), c, d) for a, b, c, d in
           zip(pe.latitude, pe.longitude, ps.latitude, ps.longitude)]
    pairs["epi_dist"] = [r[0] / 1000.0 for r in geo]
    pairs["back_azimuth"] = [r[2] for r in geo]
    pairs["hyp_dist"] = np.sqrt(pairs.epi_dist ** 2 + (pe.depth.to_numpy(float) + ps.elevation.to_numpy() / 1000.0) ** 2)
    m = pk[["event_index", "station"]].merge(pairs, on=["event_index", "station"], how="left", validate="many_to_one")
    picks = pk_in.copy()
    for col in ("back_azimuth", "epi_dist", "hyp_dist"):
        picks[col] = [repr(float(v)) for v in m[col]]
    picks["theo_arrival"] = iso_us(pk.theo)
    picks["TRes"] = [f"{v:.4f}" if np.isfinite(v) else "" for v in pk.TRes]
    terms = pd.read_csv(C.OUT / "station_terms.csv", dtype={"station": str}).set_index("station")
    assert sites <= set(terms.index), "every site needs a station term"
    term = np.full(len(pk), np.nan)
    for ph in ("p", "s"):
        m_ph = on & (pk.phase_hint == ph).to_numpy()
        term[m_ph] = terms[ph].reindex(pk.station[m_ph]).to_numpy(float)
    assert np.isfinite(term[on]).all()
    if "station_term" not in picks.columns:
        picks.insert(picks.columns.get_loc("TRes") + 1, "station_term", "")
    picks["station_term"] = [f"{v:.4f}" if np.isfinite(v) else "" for v in term]
    assert [c for c in picks.columns if c != "station_term"] == [c for c in pk_in.columns if c != "station_term"]
    picks.to_csv(C.OUT / "picks.csv", index=False)

    rows = {}
    for ev, g in pk.groupby("event_index", sort=False):
        used = pd.unique(g.station)
        c = st.loc[st.index.intersection(used)]
        tres = g.TRes.dropna().to_numpy()
        gap = azimuthal_gap(h.at[ev, "latitude"], h.at[ev, "longitude"], c.latitude.values, c.longitude.values)
        rows[ev] = {"Nsta": str(len(used)), "Npha": str(len(g)), "gap": f"{gap:.2f}",
                    "TRes_MAE": f"{np.mean(np.abs(tres)):.2f}" if len(tres) else "",
                    "TRes_MAD": f"{np.median(np.abs(tres)):.2f}" if len(tres) else ""}
    ef = pd.DataFrame.from_dict(rows, orient="index")

    out = cat.copy()
    out["time"] = iso_us(h.time.to_numpy(float))
    out["latitude"] = [f"{v:.6f}" for v in h.latitude]
    out["longitude"] = [f"{v:.6f}" for v in h.longitude]
    out["depth"] = [f"{v:.3f}" for v in h.depth]
    out["source"] = h.source.to_numpy()
    for col in ef.columns:
        out[col] = out.event_index.map(ef[col]).fillna("")
    if "raw_depth_fixed" in cat.columns:
        flag_from = "input catalogue"
    elif a.fixed_flag:
        fl = pd.read_csv(a.fixed_flag, dtype={"event_index": str}).set_index("event_index")
        f = pd.to_numeric(fl.raw_depth_fixed.reindex(out.event_index), errors="coerce")
        assert f.notna().all() and f.isin([0, 1]).all(), "every event needs raw_depth_fixed 0 or 1"
        out.insert(out.columns.get_loc("raw_depth") + 1, "raw_depth_fixed", f.astype(int).astype(str).to_numpy())
        flag_from = "--fixed-flag"
    else:
        flag_from = None
        print("no raw_depth_fixed: the input catalogue has no such column and --fixed-flag was not given")
    out.to_csv(C.OUT / "catalog.csv", index=False)

    det = starts.reindex(cat.event_index)[["depth_class", "raw_depth", "start", "reason", "adloc_located",
                                           "dz_adloc_raw", "rms", "n_inliers"]]
    det = det.rename(columns={"rms": "rms_adloc", "n_inliers": "n_inliers_adloc"})
    det.insert(0, "source", h.source.to_numpy())
    det["reverted_after_hypodd"] = reverted.to_numpy()
    det = det.join(dd[["erh", "erz", "rms"]].rename(columns={"rms": "rms_hypodd"}), how="left")
    det.index.name = "event_index"
    det.reset_index().to_csv(C.OUT / "catalog_details.csv", index=False, float_format="%.4f")

    same = {col: int((out[col] == cat[col]).sum()) for col in cat.columns}
    rr = out[out.source == "ROMPLUS"]
    num = lambda v: pd.to_numeric(v, errors="coerce").to_numpy(float)  # noqa: E731
    moved = det[det.source == "hypoDD"]
    st0 = starts.reindex(moved.index)
    dz = h.loc[moved.index, "depth"] - st0.depth
    C.write_json(C.WORK / "product.json", {
        "events": len(out), "source": out.source.value_counts().to_dict(), "columns": list(out.columns),
        "raw_depth_fixed_from": flag_from,
        "raw_depth_fixed": out.raw_depth_fixed.value_counts().to_dict() if "raw_depth_fixed" in out else None,
        "reverted_after_hypodd": {"events": int(reverted.sum()), "by_class": cls[reverted].value_counts().to_dict()},
        "source_by_start": {f"{x} -> {y}": int(n) for (x, y), n in det.groupby(["start", "source"]).size().items()},
        "picks": len(pk), "picks_with_tres": int(pk.TRes.notna().sum()), "alias_rows_without_tres": int(alias.sum()),
        "events_without_tres": int((out.TRes_MAE == "").sum()),
        "rows_equal_to_input_by_column": same,
        "check_unchanged_columns_equal_input": all(same[c] == len(out) for c in
                                                   ["event_index", "raw_time", "raw_lat", "raw_lon", "raw_depth",
                                                    "ML_ROMPLUS", "Mw_ROMPLUS", "ML_NIEP", "Mw_NIEP"]),
        "check_Nsta_Npha_equal_input": bool(same["Nsta"] == len(out) and same["Npha"] == len(out)),
        "check_romplus_time_text_equal_raw_time": bool((rr.time == rr.raw_time).all()),
        "check_romplus_rows_equal_raw_max_abs": {
            "time_s": float(np.max(np.abs(C.epoch(rr.time) - C.epoch(rr.raw_time)))),
            "lat": float(np.max(np.abs(num(rr.latitude) - num(rr.raw_lat)))),
            "lon": float(np.max(np.abs(num(rr.longitude) - num(rr.raw_lon)))),
            "depth_km": float(np.max(np.abs(num(rr.depth) - num(rr.raw_depth))))},
        "hypodd_depth_change_from_start_km": {
            "n": int(len(dz)), "median": round(float(dz.median()), 2), "p25": round(float(dz.quantile(.25)), 2),
            "p75": round(float(dz.quantile(.75)), 2)},
        "TRes_MAE_median": {"input": float(pd.to_numeric(cat.TRes_MAE, errors="coerce").median()),
                            "product": float(pd.to_numeric(out.TRes_MAE, errors="coerce").median())}})
    print(C.read_json(C.WORK / "product.json"))


if __name__ == "__main__":
    main()
