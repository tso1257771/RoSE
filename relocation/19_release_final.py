#!/usr/bin/env python
"""Last corrections of a release folder (data version 6), written as a new folder.

Reads --src, the folder written by 18_release_fixes.py, and writes the folder --out, which must not exist. No
file of --src is opened for writing: a changed file is written new (temporary name, then rename) and every other
file is a hard link.

The corrections
1. Picks made on another station's record. 18_release_fixes.py removed the earthquake traces with a component
   file that holds another station's record (build/release_fixes_removed.csv, reason "component file ...").
   The pick rows of their event and stream were made on that record; they are removed from the pick table.
   For the events that lose picks, the catalogue columns Nsta, Npha, gap, TRes_MAE and TRes_MAD are
   recomputed as 09_product.py computes them: Nsta and Npha from every remaining pick of the event, gap from
   the stations of those picks at the catalogue epicentre (positions of the earthquake metadata, and
   stations_extra.csv for the codes without waveforms), TRes_MAE the mean and TRes_MAD the median of
   |final_arrival - theo_arrival| (this reproduces the five columns of every input event; the check is part of
   the run). The source_gap_deg, source_tres_mae_s, source_tres_mad_s, source_nsta and source_npha columns of
   their earthquake traces are written from the catalogue (noise rows have no event). The hypocentres are not
   changed.
2. Responses of the stations whose station file comes from the version 5 archive (members
   files_from_old_archive of build/release_fixes.json; StationXML converted from a SeisComP inventory,
   source "sc3ml_to_stationxml"). For every metadata row of these stations and each component Z, N and E, the
   sensitivity and input unit are looked up at trace_start_time (the first channel epoch with the code,
   location and time, as the first v6 build looked it up) in that file and in the operator's station file
   (--operator-dir, NET_STA.xml as given by the FDSN station services).
   a. The stations listed in --operator-files (station, reason) are those where the release holds the
      operator's counts. Their file in rose_stationxml.zip becomes the operator's file, and the values come
      from it. The run checks that no row time falls in more than one epoch of an operator channel.
   b. The other stations keep the archive file. A row takes its values only where the operator's file gives
      the same: the three components are found in both files and agree within 0.1 % with the same unit.
   In both cases a row gets the values, status ok, no missing components and the unit only when all three
   components have a sensitivity and the unit of the band code (second letter N: M/S**2, else M/S). Every
   other row of these stations is written missing_response, no values, missing components E,N,Z.
3. Noise windows listed in --noise-remove (columns noise_window, reason) are removed from the noise metadata;
   their waveforms stay in the HDF5 files, unlisted, like the traces removed before.

Writes, besides the data files:
  build/release_final.json            settings, counts and checks
  build/release_final_cells.csv       every changed cell (file, row key, column, old, new)
  build/release_final_removed.csv     the removed pick rows and noise windows, with the reason
  rose_stationxml.zip                 the input's members in the same order, with the files of the
                                      --operator-files stations replaced by the operator's files
  SHA256SUMS                          the input's lines, with new hashes for the changed files

Usage: 19_release_final.py --src DIR --out DIR --operator-dir DIR --operator-files CSV --noise-remove CSV
       [--stations-extra CSV]
"""
import argparse
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read_inventory

HERE = Path(__file__).resolve().parent
SENS_COLS = ["trace_sensitivity_z", "trace_sensitivity_n", "trace_sensitivity_e"]
RESP_COLS = SENS_COLS + ["trace_status_physical", "trace_missing_response_components", "trace_unit_physical"]
CAT_COLS = ["Nsta", "Npha", "gap", "TRes_MAE", "TRes_MAD"]
SRC_COLS = {"source_gap_deg": "gap", "source_tres_mae_s": "TRes_MAE", "source_tres_mad_s": "TRes_MAD",
            "source_nsta": "Nsta", "source_npha": "Npha"}
NUMBER_TEXT = ("source_gap_deg", "source_tres_mae_s", "source_tres_mad_s")
AGREE = 1e-3
PICKS, CATALOG = "Enhanced_ROMPLUS_picks.csv", "Enhanced_ROMPLUS_catalog.csv"
REPORT = Path("build") / "release_final.json"
CELLS = Path("build") / "release_final_cells.csv"
REMOVED = Path("build") / "release_final_removed.csv"


def read_text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def sid(md):
    return md.station_network_code + "." + md.station_code + "." + md.station_location_code + "." + md.station_channel


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path, write):
    """Write a new file (never into an existing inode): to a temporary name, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    write(tmp)
    os.replace(tmp, path)


def cell_log(name, key, old, new, cols):
    rows = []
    for c in cols:
        d = old[c].to_numpy() != new[c].to_numpy()
        for k, a, b in zip(key[d], old[c].to_numpy()[d], new[c].to_numpy()[d]):
            rows.append((name, k, c, a, b))
    return rows


def seconds(values):
    v = pd.Series(np.asarray(values, dtype=object))
    t = pd.to_datetime(v.where(v != ""), format="ISO8601")
    return ((t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(float)


def azimuthal_gap(event_lat, event_lon, station_lats, station_lons):
    """Largest azimuthal gap (degrees) of the stations seen from the event (09_product.py)."""
    lat1, lon1 = np.radians(event_lat), np.radians(event_lon)
    lat2, lon2 = np.radians(station_lats), np.radians(station_lons)
    d_lon = lon2 - lon1
    y = np.sin(d_lon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(d_lon)
    azimuths = np.sort((np.degrees(np.arctan2(y, x)) + 360) % 360)
    if len(azimuths) < 2:
        return 360.0
    return float(np.max(np.append(np.diff(azimuths), 360.0 - (azimuths[-1] - azimuths[0]))))


def station_positions(src, extra):
    """common.py release_stations (earthquake metadata of the release) plus stations_extra.csv."""
    cols = ["station_code", "station_latitude_deg", "station_longitude_deg"]
    s = pd.concat([pd.read_csv(f, usecols=cols, dtype={"station_code": str})
                   for f in sorted((src / "rose").glob("metadata[0-9]*.csv"))]).drop_duplicates()
    assert s.station_code.is_unique, "a station code has more than one position"
    st = pd.DataFrame({"station": s.station_code.to_numpy(), "latitude": s.station_latitude_deg.to_numpy(float),
                       "longitude": s.station_longitude_deg.to_numpy(float)})
    ex = pd.read_csv(extra, comment="#", dtype={"station": str})[["station", "latitude", "longitude"]]
    st = pd.concat([st, ex], ignore_index=True).set_index("station")
    assert st.index.is_unique
    return st


def event_stats(pk, cat, st):
    """The five catalogue columns (text) of every event of pk, as 09_product.py writes them."""
    res = seconds(pk.final_arrival) - seconds(pk.theo_arrival)
    lat = cat.set_index("event_index").latitude.astype(float)
    lon = cat.set_index("event_index").longitude.astype(float)
    rows = {}
    for ev, g in pk.assign(_r=res).groupby("event_index", sort=False):
        used = pd.unique(g.station)
        c = st.loc[st.index.intersection(used)]
        r = g._r.dropna().to_numpy()
        gap = azimuthal_gap(lat[ev], lon[ev], c.latitude.values, c.longitude.values)
        rows[ev] = {"Nsta": str(len(used)), "Npha": str(len(g)), "gap": f"{gap:.2f}",
                    "TRes_MAE": f"{np.mean(np.abs(r)):.2f}" if len(r) else "",
                    "TRes_MAD": f"{np.median(np.abs(r)):.2f}" if len(r) else ""}
    return pd.DataFrame.from_dict(rows, orient="index")


def epochs(files):
    """Channel epochs with a response (sensitivity, upper-case input unit), in file and inventory order."""
    rows = []
    for m in sorted(files):
        inv = read_inventory(io.BytesIO(files[m]), format="STATIONXML")
        for net in inv.networks:
            for sta in net.stations:
                for cha in sta.channels:
                    if cha.response is None:
                        continue
                    s = cha.response.instrument_sensitivity
                    val = np.nan if s is None or s.value in (None, 0) else float(s.value)
                    unit = str(s.input_units).upper() if s is not None and s.input_units else None
                    rows.append((f"{net.code}.{sta.code}.{cha.location_code}.{cha.code}",
                                 cha.start_date.timestamp if cha.start_date else -np.inf,
                                 cha.end_date.timestamp if cha.end_date else np.inf, val, unit))
    return pd.DataFrame(rows, columns=["tid", "start", "end", "sens", "unit"])


def lookup(tab, tids, times):
    """Sensitivity, unit and found flag of the first epoch holding each (channel, time)."""
    sens, unit = np.full(len(tids), np.nan), np.full(len(tids), None, dtype=object)
    found = np.zeros(len(tids), bool)
    by = {k: g for k, g in tab.groupby("tid", sort=False)}
    for tid, idx in pd.Series(np.arange(len(tids))).groupby(pd.Series(tids)).indices.items():
        g = by.get(tid)
        if g is None:
            continue
        for r in g.itertuples():
            hit = idx[(~found[idx]) & (times[idx] >= r.start) & (times[idx] <= r.end)]
            found[hit], sens[hit], unit[hit] = True, r.sens, r.unit
    return sens, unit, found


def epoch_count(tab, tids, times):
    """Number of epochs holding each (channel, time)."""
    n = np.zeros(len(tids), int)
    by = {k: g for k, g in tab.groupby("tid", sort=False)}
    for tid, idx in pd.Series(np.arange(len(tids))).groupby(pd.Series(tids)).indices.items():
        g = by.get(tid)
        if g is None:
            continue
        for r in g.itertuples():
            n[idx] += (times[idx] >= r.start) & (times[idx] <= r.end)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="release folder written by 18_release_fixes.py")
    ap.add_argument("--out", required=True, help="new release folder (must not exist)")
    ap.add_argument("--operator-dir", required=True, help="operators' station files NET_STA.xml (FDSN station)")
    ap.add_argument("--operator-files", required=True, help="CSV station,reason: stations given the operator's file")
    ap.add_argument("--noise-remove", required=True, help="CSV noise_window,reason of the windows to remove")
    ap.add_argument("--stations-extra", default=str(HERE / "stations_extra.csv"))
    a = ap.parse_args()
    src, out, opdir = Path(a.src).resolve(), Path(a.out).resolve(), Path(a.operator_dir).resolve()
    assert not out.exists(), f"{out} exists"
    assert not out.is_relative_to(src) and not src.is_relative_to(out), "--out and --src must not nest"
    nr = pd.read_csv(a.noise_remove, dtype=str, keep_default_na=False, comment="#")
    assert list(nr.columns) == ["noise_window", "reason"] and nr.noise_window.is_unique
    opl = pd.read_csv(a.operator_files, dtype=str, keep_default_na=False, comment="#")
    assert list(opl.columns) == ["station", "reason"] and opl.station.is_unique
    op_stations = set(opl.station)
    rep = {"input": src.name, "output": out.name, "operator_dir": opdir.name,
           "noise_remove": {"file": Path(a.noise_remove).name, "sha256": sha256(a.noise_remove)},
           "operator_files": {"file": Path(a.operator_files).name, "sha256": sha256(a.operator_files),
                              "stations": sorted(op_stations)}}
    cells, removed = [], []

    # ---- 1. picks made on another station's record, and the catalogue columns of their events
    pk = read_text(src / PICKS)
    assert pk.to_csv(index=False).encode() == (src / PICKS).read_bytes(), "picks: text round trip changes bytes"
    cat = read_text(src / CATALOG)
    assert cat.to_csv(index=False).encode() == (src / CATALOG).read_bytes(), "catalogue: round trip changes bytes"
    rm18 = read_text(src / "build" / "release_fixes_removed.csv")
    comp = rm18[rm18.reason.str.startswith("component file")]
    keys = set(zip(comp.source_id, sid(comp)))
    drop = np.array([k in keys for k in zip(pk.event_index, pk.station_id)])
    pk_new = pk[~drop].reset_index(drop=True)
    gone = pk[drop]
    for r in gone.itertuples():
        removed.append((PICKS, f"{r.event_index} {r.station_id} {r.station} {r.phase_hint} {r.pick_source}",
                        "picked on a record whose component file holds another station's record "
                        "(its trace was removed by 18_release_fixes.py)", ""))
    st = station_positions(src, a.stations_extra)
    before = event_stats(pk, cat, st)
    c_in = cat.set_index("event_index")
    assert set(before.index) == set(c_in.index), "an event without picks"
    repro = (before[CAT_COLS] == c_in.loc[before.index, CAT_COLS]).to_numpy()
    assert repro.all(), f"the rule does not reproduce the catalogue: {(~repro).sum(axis=0)}"
    affected = sorted(set(gone.event_index))
    after = event_stats(pk_new[pk_new.event_index.isin(affected)], cat, st)
    assert set(after.index) == set(affected)
    cat_new = cat.copy()
    hit = cat_new.event_index.isin(affected).to_numpy()
    for col in CAT_COLS:
        cat_new.loc[hit, col] = cat_new.event_index[hit].map(after[col]).to_numpy()
    cells += cell_log(CATALOG, cat.event_index.to_numpy(), cat, cat_new, CAT_COLS)
    rep["picks"] = {"rows_in": len(pk), "rows_removed": int(drop.sum()), "rows_out": len(pk_new),
                    "removed_by_stream": gone.station_id.value_counts().to_dict(),
                    "removed_by_phase_and_source": {f"{p} {s}": int(n) for (p, s), n in
                                                    gone.groupby(["phase_hint", "pick_source"]).size().items()},
                    "traces_of_18_removed_for_component_files": len(keys)}
    rep["catalogue"] = {"rule_reproduces_every_input_event": int(len(before)), "events_changed": len(affected),
                        "per_event": {ev: {col: [c_in.at[ev, col], after.at[ev, col]] for col in CAT_COLS}
                                      for ev in affected}}
    cat_idx = cat_new.set_index("event_index")

    # ---- 2. responses of the stations whose file comes from the version 5 archive
    fx = json.loads((src / "build" / "release_fixes.json").read_text())
    members = sorted(fx["stationxml"]["files_from_old_archive"])
    with zipfile.ZipFile(src / "rose_stationxml.zip") as z:
        arch = {m: z.read(m) for m in members}
    ops = {}
    for m in members:
        f = opdir / f"{m.split('/')[1]}_{m.split('/')[2][:-4]}.xml"
        if f.is_file():
            ops[m] = f.read_bytes()
    t_arch, t_op = epochs(arch), epochs(ops)
    stations = {m.split("/")[1] + "." + m.split("/")[2][:-4] for m in members}
    member_of = {m.split("/")[1] + "." + m.split("/")[2][:-4]: m for m in members}
    assert op_stations <= stations, op_stations - stations
    assert all(member_of[s] in ops for s in op_stations), "a listed station without an operator file"
    replaced = {member_of[s]: ops[member_of[s]] for s in sorted(op_stations)}
    rep["responses"] = {"stations": len(stations), "operator_files": len(ops),
                        "stations_without_operator_file": sorted(stations - {
                            m.split("/")[1] + "." + m.split("/")[2][:-4] for m in ops}),
                        "operator_file_sha256": {m: hashlib.sha256(b).hexdigest() for m, b in sorted(ops.items())},
                        "files": {}}

    def responses(md):
        """Response columns of md after rule 2, the rows of the stations, and the rows given a response."""
        new = md[RESP_COLS].copy()
        at = (md.station_network_code + "." + md.station_code).isin(stations).to_numpy()
        ok_rows = np.zeros(len(md), bool)
        if not at.any():
            return new, at, ok_rows
        sub = md[at]
        t = np.array([UTCDateTime(x).timestamp for x in sub.trace_start_time])
        base = sid(sub).to_numpy(dtype=object)
        want = np.where(sub.station_channel.str[1].to_numpy() == "N", "M/S**2", "M/S")
        on_op = (sub.station_network_code + "." + sub.station_code).isin(op_stations).to_numpy()
        ok, vals, unit0 = np.ones(len(sub), bool), {}, None
        for comp in "ZNE":
            tids = base + comp
            sa, ua, fa = lookup(t_arch, tids, t)
            so, uo, fo = lookup(t_op, tids, t)
            assert (epoch_count(t_op, tids, t)[on_op] <= 1).all(), "a row time in more than one operator epoch"
            agree = fa & fo & (sa > 0) & (np.abs(sa - so) <= AGREE * np.abs(sa))
            agree &= np.array([x == y == w for x, y, w in zip(ua, uo, want)])
            from_op = fo & (so > 0) & np.array([y == w for y, w in zip(uo, want)])
            ok &= np.where(on_op, from_op, agree)
            vals[comp] = np.where(on_op, so, sa)
            u = np.where(on_op, uo, ua)
            unit0 = u if unit0 is None else unit0
        new.loc[at, "trace_status_physical"] = np.where(ok, "ok", "missing_response")
        new.loc[at, "trace_missing_response_components"] = np.where(ok, "", "E,N,Z")
        new.loc[at, "trace_unit_physical"] = [u if k else "" for u, k in zip(unit0, ok)]
        for comp in "ZNE":
            new.loc[at, f"trace_sensitivity_{comp.lower()}"] = [str(float(v)) if k else ""
                                                                for v, k in zip(vals[comp], ok)]
        ok_rows[np.flatnonzero(at)[ok]] = True
        return new, at, ok_rows

    # ---- metadata files
    files = sorted((src / "rose").glob("metadata*.csv"))
    new_md, per_file, found_windows = {}, {}, set()
    why = nr.set_index("noise_window").reason
    for f in files:
        md = read_text(f)
        assert md.to_csv(index=False).encode() == f.read_bytes(), f"{f.name}: text round trip changes bytes"
        assert md.trace_name_original.is_unique
        noise = f.name.startswith("metadatanoise")
        new = md.copy()
        ev = np.zeros(len(md), bool) if noise else md.source_id.isin(affected).to_numpy()
        for col, cc in SRC_COLS.items():
            new.loc[ev, col] = md.source_id[ev].map(cat_idx[cc]).to_numpy()
        resp, at, ok_rows = responses(md)
        new[RESP_COLS] = resp
        rm = md.trace_name_original.isin(nr.noise_window).to_numpy() if noise else np.zeros(len(md), bool)
        found_windows |= set(md.trace_name_original[rm])
        for r in md[rm].itertuples():
            removed.append((f.name, r.trace_name_original, why[r.trace_name_original], r.split))
        key = md.trace_name_original.to_numpy()
        cells += cell_log(f.name, key[~rm], md[~rm], new[~rm], list(SRC_COLS) + RESP_COLS)
        changed_resp = (md[RESP_COLS].to_numpy() != new[RESP_COLS].to_numpy()).any(axis=1) & ~rm
        per_file[f.name] = {"rows_in": len(md), "rows_removed": int(rm.sum()), "rows_of_affected_events": int(ev.sum()),
                            "rows_at_the_stations": int(at.sum()), "rows_given_a_response": int(ok_rows.sum()),
                            "rows_response_changed": int(changed_resp.sum()),
                            "rows_response_set": int((changed_resp & ok_rows).sum()),
                            "rows_response_cleared": int((changed_resp & ~ok_rows).sum())}
        new_md[f.name] = (new[~rm].reset_index(drop=True), at[~rm], ok_rows[~rm])
    assert found_windows == set(nr.noise_window), set(nr.noise_window) - found_windows
    rep["responses"]["files"] = {k: v for k, v in per_file.items() if v["rows_at_the_stations"]}
    rep["metadata"] = per_file
    rows_at = pd.concat([d[at] for d, at, _ in new_md.values()])
    rep["responses"]["rows_at_the_stations"] = int(len(rows_at))
    rep["responses"]["rows_ok_by_stream"] = sid(rows_at[rows_at.trace_status_physical == "ok"]).value_counts().to_dict()
    rep["responses"]["rows_missing_by_stream"] = sid(
        rows_at[rows_at.trace_status_physical != "ok"]).value_counts().to_dict()
    op_rows = (rows_at.station_network_code + "." + rows_at.station_code).isin(op_stations)
    rep["responses"]["rows_ok_from_operator_files"] = int((op_rows & (rows_at.trace_status_physical == "ok")).sum())
    rep["responses"]["rows_ok_where_both_files_agree"] = int((~op_rows & (rows_at.trace_status_physical == "ok"))
                                                             .sum())
    rep["responses"]["rows_missing"] = int((rows_at.trace_status_physical != "ok").sum())

    # ---- write the changed files, then the links
    changed = {}
    if drop.any():
        changed[PICKS] = out / PICKS
        write_new(changed[PICKS], lambda p: pk_new.to_csv(p, index=False))
    if affected:
        changed[CATALOG] = out / CATALOG
        write_new(changed[CATALOG], lambda p: cat_new.to_csv(p, index=False))
    files_with_cells = {x[0] for x in cells}
    for f in files:
        d = new_md[f.name][0]
        if per_file[f.name]["rows_removed"] or f.name in files_with_cells:
            changed[f.name] = out / "rose" / f.name
            write_new(changed[f.name], lambda p, d=d: d.to_csv(p, index=False))
    with zipfile.ZipFile(src / "rose_stationxml.zip") as z:
        infos = z.infolist()
        zbytes = {i.filename: z.read(i.filename) for i in infos}
    stamp = time.gmtime(max(os.stat(opdir / f"{m.split('/')[1]}_{m.split('/')[2][:-4]}.xml").st_mtime
                            for m in replaced))[:6] if replaced else None

    def write_zip(p):
        with zipfile.ZipFile(p, "w") as zo:
            for i in infos:
                zi = zipfile.ZipInfo(i.filename, date_time=stamp if i.filename in replaced else i.date_time)
                zi.compress_type, zi.external_attr = i.compress_type, i.external_attr
                zo.writestr(zi, replaced.get(i.filename, zbytes[i.filename]))
    if replaced:
        assert set(replaced) <= set(zbytes)
        changed["rose_stationxml.zip"] = out / "rose_stationxml.zip"
        write_new(changed["rose_stationxml.zip"], write_zip)
    rep["zip"] = {"members": len(infos), "replaced_by_operator_files": sorted(replaced),
                  "operator_file_sha256": {m: hashlib.sha256(b).hexdigest() for m, b in replaced.items()}}
    write_new(out / CELLS, lambda p: pd.DataFrame(cells, columns=["file", "key", "column", "old", "new"]).to_csv(
        p, index=False))
    write_new(out / REMOVED, lambda p: pd.DataFrame(removed, columns=["file", "key", "reason", "split"]).to_csv(
        p, index=False))
    skip = {str(Path("rose") / n) for n in changed if n.startswith("metadata")} | {
        n for n in changed if not n.startswith("metadata")} | {
        "SHA256SUMS", str(REPORT), str(CELLS), str(REMOVED)}
    linked = 0
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_dir() or str(rel) in skip or p.name.endswith(".partial"):
            continue
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        os.link(p, out / rel)
        linked += 1
    sums = []
    for line in (src / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(None, 1)
        key = Path(name).name      # a line may give the bare name or rose/<name>
        sums.append(f"{sha256(changed[key]) if key in changed else h}  {name}")
    assert set(changed) <= {Path(line.split(None, 1)[1]).name for line in sums}
    write_new(out / "SHA256SUMS", lambda p: p.write_text("\n".join(sums) + "\n"))

    # ---- checks of the written files
    chk = {}
    back = read_text(out / PICKS)
    chk["picks_equal_input_without_the_removed_rows"] = bool(
        list(back.columns) == list(pk.columns) and back.equals(pk_new))
    cat_back = read_text(out / CATALOG)
    cb = cat_back.set_index("event_index")
    other = [c for c in cb.columns if c not in CAT_COLS]
    chk["catalogue_only_five_columns_of_the_affected_events_changed"] = bool(
        (cb.index == c_in.index).all() and (cb[other].to_numpy() == c_in[other].to_numpy()).all()
        and set(cb.index[(cb[CAT_COLS].to_numpy() != c_in[CAT_COLS].to_numpy()).any(axis=1)]) <= set(affected))
    again = event_stats(back, cat_back, st)
    chk["catalogue_rule_reproduces_every_event_of_the_new_pick_table"] = bool(
        set(again.index) == set(cb.index) and (again[CAT_COLS] == cb.loc[again.index, CAT_COLS]).to_numpy().all())
    md_ok, src_ok, resp_ok = True, True, True
    for f in files:
        b, o = read_text(out / "rose" / f.name), read_text(f)
        noise = f.name.startswith("metadatanoise")
        keep = ~o.trace_name_original.isin(nr.noise_window).to_numpy() if noise else np.ones(len(o), bool)
        oo = o[keep].reset_index(drop=True)
        same_rows = list(b.columns) == list(o.columns) and len(b) == len(oo) and (
            b.trace_name_original.to_numpy() == oo.trace_name_original.to_numpy()).all()
        outside = [c for c in o.columns if c not in list(SRC_COLS) + RESP_COLS
                   and (b[c].to_numpy() != oo[c].to_numpy()).any()]
        d_src = (b[list(SRC_COLS)].to_numpy() != oo[list(SRC_COLS)].to_numpy()).any(axis=1)
        d_resp = (b[RESP_COLS].to_numpy() != oo[RESP_COLS].to_numpy()).any(axis=1)
        at = (b.station_network_code + "." + b.station_code).isin(stations).to_numpy()
        md_ok &= bool(same_rows and not outside and not (d_src & ~b.source_id.isin(affected).to_numpy()).any()
                      and not (d_resp & ~at).any())
        if not noise:
            e = cat_idx.reindex(b.source_id)
            for col, cc in SRC_COLS.items():
                if col in NUMBER_TEXT:
                    x, y = pd.to_numeric(b[col], errors="coerce").to_numpy(), pd.to_numeric(
                        e[cc], errors="coerce").to_numpy()
                    src_ok &= bool(((x == y) | (np.isnan(x) & np.isnan(y))).all())
                else:
                    src_ok &= bool((b[col].to_numpy() == e[cc].to_numpy()).all())
        s = b[at]
        okr = (s.trace_status_physical == "ok").to_numpy()
        resp_ok &= bool((okr | (s.trace_status_physical == "missing_response").to_numpy()).all()
                        and ((s[SENS_COLS] != "").all(axis=1).to_numpy() == okr).all()
                        and ((s[SENS_COLS] == "").all(axis=1).to_numpy() == ~okr).all()
                        and ((s.trace_missing_response_components == "").to_numpy() == okr).all())
    chk["metadata_only_listed_rows_removed_and_only_source_and_response_columns_changed"] = md_ok
    chk["earthquake_source_columns_equal_the_catalogue"] = src_ok
    chk["rows_at_the_stations_ok_with_three_values_or_missing_with_none"] = resp_ok
    with zipfile.ZipFile(out / "rose_stationxml.zip") as zb:
        chk["zip_members_equal_the_input_except_the_operator_files"] = bool(
            [i.filename for i in zb.infolist()] == [i.filename for i in infos] and zb.testzip() is None
            and all(zb.read(n) == replaced.get(n, zbytes[n]) for n in zbytes))
    chk["sha256sums_lines"] = len(sums)
    rep["checks"] = chk
    rep["changed_files"] = sorted(changed)
    rep["linked_files"] = linked
    rep["cells_changed"] = len(cells)
    rep["noise_windows_removed"] = {"rows": int(sum(v["rows_removed"] for v in per_file.values())),
                                    "by_reason": nr.reason.value_counts().to_dict(),
                                    "by_split": pd.Series([x[3] for x in removed if x[0] != PICKS],
                                                          dtype=object).value_counts().to_dict()}
    assert all(v for v in chk.values() if isinstance(v, bool)), chk
    write_new(out / REPORT, lambda p: p.write_text(json.dumps(rep, indent=1, default=str)))
    print(json.dumps({k: rep[k] for k in ("picks", "catalogue", "noise_windows_removed", "checks", "changed_files",
                                          "cells_changed")}, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep["responses"].items() if k not in ("files", "operator_file_sha256")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
