"""Correct defects of a release folder (data version 6) and write the result as a new folder.

Reads the release --src and writes the folder --out, which must not exist. No file of --src is opened for
writing: a changed file is written new (temporary name, then rename) and every other file is a hard link,
as in step 11.

The corrections
1. Labels and path values from another station's pick. The release build chose a trace's label among the
   pick rows of its stream (station_id) and phase; on a few streams the pick table holds rows of a second
   station code (alias rows: TIR, BUC, BUC1, SCHL). Data version 6 already wrote no new label from such a
   row (build/alias_labels_not_written.csv) and made no new trace for a stream whose picks are all of
   another code (stage2_build.py). Here the same rule is applied to the labels kept from version 5:
     the pick of a trace and phase is the pick row of its event, stream and phase whose station code is
     the trace's station code, with the highest final SNR, then the earliest final time;
   the label columns (time, status, SNR, residual, theoretical and manual time, sample, in_window) and the
   path columns (back azimuth, epicentral and hypocentral distance of the P pick, else the S pick) are
   written from that pick, as create_HDF5.py and convert.py write them (copied below from v6common.py).
   A trace left with no label of either phase is removed from the metadata (its waveform stays in the
   HDF5 file, unlisted, like the traces the v6 build removed). The pick table keeps every row: the alias
   rows stay as bulletin picks of their own station, but the relocation does not use them (common.py
   load_picks drops them), so their theoretical time, residual and station term are empty.
2. final_snr = inf. Three repicks lie 0.05 to 0.07 s before the start of their record, so the noise window
   of the SNR is empty; the value is written empty in the pick table and in trace_p_snr_db.
3. Station fields. Each station code has one position in the earthquake metadata (relocation/common.py
   release_stations checks it). Noise rows with another latitude, longitude or elevation get that
   position; a noise or earthquake row with another or an empty region gets the station's region when its
   earthquake rows have exactly one non-empty region.
4. rose_stationxml.zip. The sensitivities of the metadata were read from the build's station folder
   (metadata/stationxml, stage2_build.py and create_HDF5.py), not from the files of the old archive. For
   every network and station of the earthquake metadata, the noise metadata and the pick table, the new
   archive holds, unchanged, the file of that folder; a station without a file there keeps its file of
   the old archive (the earthquake build found no response for it, so its earthquake rows give no
   sensitivity; 17 noise windows of two such stations, GE.PSZ and GE.TIRR, have one). Layout
   rose_stationxml/NET/STA.xml, as before.
5. Sensitivities. Where trace_sensitivity_z/n/e holds a value and the new archive gives another value for
   that channel at trace_start_time (the response looked up as create_HDF5.py get_sensitivity does:
   the first channel epoch of the station file that holds the time), the archive's value is written.
6. Component files of another station. create_HDF5.py takes the files of a trace by their names,
   sac/{year}/{event}/{NET.STA.LOC.CHA}.sac, and looks up the sensitivity with the codes of the SAC header.
   A few files hold the record of a second station under the first station's name (their header names
   the second station and their samples equal its file's). Every earthquake trace is checked: the
   network, station, location and channel of the header of each of its three files must equal the file
   name. A trace with a component file of another station is removed from the metadata, like the traces
   of correction 1.
7. Noise windows without a response. A noise row with trace_status_physical = missing_response, no
   sensitivity, and a station file from the build's station folder that gives Z, N and E values at
   trace_start_time gets those values, status ok, no missing components, and the unit, when the
   earthquake trace of the same station and band nearest in time is ok with the same three values (the
   unit is that trace's). The rows with a station file from the old archive are left as they are.
The catalogue is not changed.

Writes, besides the data files:
  build/release_fixes.json            settings, counts and checks
  build/release_fixes_cells.csv       every changed metadata or pick cell (file, row key, column, old, new)
  build/release_fixes_removed.csv     the removed earthquake traces and the reason
  SHA256SUMS                          the input's lines, with new hashes for the changed files

Usage: 18_release_fixes.py --src DIR --out DIR --stationxml-dir DIR --sac-dir DIR
"""
import argparse
import hashlib
import io
import json
import os
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read_inventory

LABEL_MAP = {"arrival_time": "final_arrival", "status": "pick_source", "snr_db": "final_snr",
             "residual_s": "TRes", "theoretical_time": "theo_arrival", "manual_time": "manual_arrival"}
PATH_MAP = {"path_back_azimuth_deg": "back_azimuth", "path_ep_distance_km": "epi_dist",
            "path_hyp_distance_km": "hyp_dist"}
LABEL_COLS = [f"trace_{ph}_{k}" for ph in "ps" for k in [*LABEL_MAP, "arrival_sample", "in_window"]]
FIX_COLS = LABEL_COLS + list(PATH_MAP)
POS_COLS = ["station_latitude_deg", "station_longitude_deg", "station_elevation_m"]
SENS_COLS = ["trace_sensitivity_z", "trace_sensitivity_n", "trace_sensitivity_e"]
RESP_COLS = SENS_COLS + ["trace_status_physical", "trace_missing_response_components", "trace_unit_physical"]
REMOVED_COLS = ["trace_name", "trace_name_original", "source_id", "station_network_code", "station_code",
                "station_location_code", "station_channel", "split", "file", "reason"]
REPORT = Path("build") / "release_fixes.json"
CELLS = Path("build") / "release_fixes_cells.csv"
REMOVED = Path("build") / "release_fixes_removed.csv"
ZIP_TIME = (2026, 11, 30, 0, 0, 0)


def read_text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def sid(md):
    return md.station_network_code + "." + md.station_code + "." + md.station_location_code + "." + md.station_channel


def dedupe(picks):
    """v6common.py dedupe (create_HDF5.py:106-117): per event, stream and phase, the highest final SNR,
    then the earliest final time."""
    w = picks.copy()
    w["_snr"] = pd.to_numeric(w.final_snr, errors="coerce").fillna(-np.inf)
    w["_t"] = pd.to_datetime(w.final_arrival, errors="coerce")
    w = w.sort_values(["event_index", "station_id", "phase_hint", "_snr", "_t"],
                      ascending=[True, True, True, False, True])
    return w.drop_duplicates(["event_index", "station_id", "phase_hint"], keep="first").drop(columns=["_snr", "_t"])


def sample_index(arrival, start):
    """v6common.py sample_index (create_HDF5.py:223-231)."""
    return int(round((UTCDateTime(arrival) - UTCDateTime(start)) * 100))


def labels(md, picks_dd):
    """v6common.py labels (create_HDF5.py:333-387, convert.py:119-128): label and path columns from the
    deduplicated text pick table; a sample of -1 is written empty; in_window is 0 <= sample < npts."""
    keys = pd.MultiIndex.from_arrays([md.source_id, sid(md)])
    rows = {ph: picks_dd[picks_dd.phase_hint == ph].set_index(["event_index", "station_id"]).reindex(keys)
            for ph in "ps"}
    out = pd.DataFrame(index=md.index)
    npts = md.trace_npts.astype(int).values
    for ph in "ps":
        r = rows[ph]
        has = r.final_arrival.notna().values
        for col, src in LABEL_MAP.items():
            out[f"trace_{ph}_{col}"] = np.where(has, r[src].fillna("").values, "")
        smp = np.array([sample_index(a, s) if h else 0 for a, s, h in
                        zip(r.final_arrival.values, md.trace_start_time.values, has)])
        out[f"trace_{ph}_arrival_sample"] = np.where(has & (smp != -1), smp.astype(str), "")
        out[f"trace_{ph}_in_window"] = np.where(has & (smp >= 0) & (smp < npts), "True", "False")
    use_p = rows["p"].final_arrival.notna().values
    for col, src in PATH_MAP.items():
        out[col] = np.where(use_p, rows["p"][src].fillna("").values, rows["s"][src].fillna("").values)
    return out


def epoch_table(files):
    """Channel epochs with a response, in file and inventory order (obspy's get_response returns the first
    channel whose code, location and epoch match). files: {member name: StationXML bytes}."""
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
                    rows.append((f"{net.code}.{sta.code}.{cha.location_code}.{cha.code}",
                                 cha.start_date.timestamp if cha.start_date else -np.inf,
                                 cha.end_date.timestamp if cha.end_date else np.inf, val))
    return pd.DataFrame(rows, columns=["tid", "start", "end", "sens"])


def lookup(tab, tids, times):
    """Sensitivity of the first epoch holding each (channel, time); NaN where none."""
    out = np.full(len(tids), np.nan)
    found = np.zeros(len(tids), bool)
    groups = pd.Series(np.arange(len(tids))).groupby(pd.Series(tids)).indices
    by = {k: g for k, g in tab.groupby("tid", sort=False)}
    for tid, idx in groups.items():
        g = by.get(tid)
        if g is None:
            continue
        for r in g.itertuples():
            hit = idx[(~found[idx]) & (times[idx] >= r.start) & (times[idx] <= r.end)]
            found[hit] = True
            out[hit] = r.sens
    return out


def sac_codes(path):
    """NET, STA, LOC, CHA of a SAC header (knetwk byte 608, kstnm 440, khole 464, kcmpnm 600); None when the
    file is missing."""
    try:
        with open(path, "rb") as f:
            b = f.read(632)
    except FileNotFoundError:
        return None
    endian = "<" if struct.unpack("<i", b[304:308])[0] == 6 else ">"
    assert struct.unpack(endian + "i", b[304:308])[0] == 6, f"{path}: not a SAC file"

    def text(off):
        v = b[off:off + 8].decode("ascii", "replace").replace("\x00", " ").strip()
        return "" if v == "-12345" else v
    return text(608), text(440), text(464), text(600)


def other_station_files(md, sacdir):
    """For each trace, the SAC files of its event and stream whose header names other codes:
    'RO.SCHL..HHZ.sac holds RO.SCHLR..HHZ', ...; '' when all three agree. A missing file is an error."""
    names = [(i, f"{ev[:4]}/{ev[5:]}/{s}{c}.sac") for i, (ev, s) in enumerate(zip(md.source_id, sid(md)))
             for c in "ZNE"]
    with ThreadPoolExecutor(16) as ex:
        codes = list(ex.map(lambda n: sac_codes(sacdir / n[1]), names))
    out = [""] * len(md)
    for (i, n), c in zip(names, codes):
        assert c is not None, f"{n}: missing"
        want = tuple(Path(n).name[:-4].split("."))
        if c != want:
            out[i] = (out[i] + "; " if out[i] else "") + f"{Path(n).name} holds {'.'.join(c)}"
    return np.array(out, dtype=object)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True, help="new release folder (must not exist)")
    ap.add_argument("--stationxml-dir", required=True, help="the build's station folder, files NET_STA.xml")
    ap.add_argument("--sac-dir", required=True, help="the build's SAC folder, sac/{year}/{event}/NET.STA.LOC.CHA.sac")
    a = ap.parse_args()
    src, out, sxdir = Path(a.src).resolve(), Path(a.out).resolve(), Path(a.stationxml_dir).resolve()
    sacdir = Path(a.sac_dir).resolve()
    assert not out.exists(), f"{out} exists"
    rep = {"input": src.name, "output": out.name, "stationxml_dir": sxdir.name, "sac_dir": sacdir.name}
    cells = []

    # ---- 2. pick table: final_snr inf -> empty
    pk_path = src / "Enhanced_ROMPLUS_picks.csv"
    pk = read_text(pk_path)
    assert pk.to_csv(index=False).encode() == pk_path.read_bytes(), "picks: text round trip changes bytes"
    bad_snr = ~np.isfinite(pd.to_numeric(pk.final_snr, errors="coerce").to_numpy())
    assert set(pk.final_snr[bad_snr]) == {"inf"}, set(pk.final_snr[bad_snr])
    pk_new = pk.copy()
    pk_new.loc[bad_snr, "final_snr"] = ""
    pkey = (pk.event_index + " " + pk.station_id + " " + pk.station + " " + pk.phase_hint).to_numpy()
    cells += cell_log("Enhanced_ROMPLUS_picks.csv", pkey, pk, pk_new, ["final_snr"])
    rep["picks"] = {"rows": len(pk), "final_snr_inf_set_empty": int(bad_snr.sum()), "rows_inf": list(pkey[bad_snr])}

    # ---- 1. labels and paths from the trace's own station code
    alias = pk_new.station != pk_new.station_id.str.split(".").str[1]
    rep["picks"]["alias_rows_kept"] = int(alias.sum())
    dd_in = dedupe(pk)
    dd_any = dedupe(pk_new)
    dd_own = dedupe(pk_new[~alias])
    eq_files = sorted((src / "rose").glob("metadata[0-9]*.csv"))
    # labels the v6 build left unwritten because their pick is of another station code
    skipped = read_text(src / "build" / "alias_labels_not_written.csv")
    new_md, removed_all, per_file, sac_rep = {}, [], {}, {}
    for f in eq_files:
        md = read_text(f)
        assert md.to_csv(index=False).encode() == f.read_bytes(), f"{f.name}: text round trip changes bytes"
        before = labels(md, dd_in)          # the input's rule on the input's picks
        for r in skipped[skipped.file == f.name].itertuples():
            row = (md.trace_name == r.trace_name).to_numpy()
            assert row.sum() == 1
            for k in [*LABEL_MAP, "arrival_sample"]:
                before.loc[row, f"trace_{r.phase}_{k}"] = ""
            before.loc[row, f"trace_{r.phase}_in_window"] = "False"
        mism = {c: int((before[c].to_numpy() != md[c].to_numpy()).sum()) for c in FIX_COLS
                if (before[c].to_numpy() != md[c].to_numpy()).any()}
        assert not mism, f"{f.name}: the input rule does not give the input columns {mism}"
        own, anyc = labels(md, dd_own), labels(md, dd_any)
        changed = np.zeros(len(md), bool)
        by_snr = np.zeros(len(md), bool)
        for c in FIX_COLS:
            changed |= own[c].to_numpy() != md[c].to_numpy()
            by_snr |= anyc[c].to_numpy() != md[c].to_numpy()
        new = md.copy()
        for c in FIX_COLS:
            new.loc[changed, c] = own.loc[changed, c]
        nolabel = changed & (new.trace_p_arrival_time == "").to_numpy() & (new.trace_s_arrival_time == "").to_numpy()
        # ---- 6. component files of another station
        hdr = other_station_files(md, sacdir)
        other = hdr != ""
        drop = nolabel | other
        keep = changed & ~drop
        tkey = md.trace_name_original.to_numpy()
        cells += cell_log(f.name, tkey[keep], md[keep], new[keep], FIX_COLS)
        if drop.any():
            reason = np.where(other, "component file of another station: " + hdr,
                              "no label of the trace's own station code")
            removed_all.append(md.loc[drop, REMOVED_COLS[:8]].assign(file=f.name, reason=reason[drop]))
        sac_rep[f.name] = {"traces_checked": len(md), "traces_with_a_file_of_another_station": int(other.sum())}
        by_col = {c: int(((own[c].to_numpy() != md[c].to_numpy()) & keep).sum()) for c in FIX_COLS}
        per_file[f.name] = {"rows": len(md), "rows_changed": int(keep.sum()), "rows_removed": int(drop.sum()),
                            "rows_removed_no_own_label": int((nolabel & ~other).sum()),
                            "rows_removed_file_of_another_station": int(other.sum()),
                            "rows_changed_by_the_emptied_snr": int((keep & by_snr).sum()),
                            "cells_changed_by_column": {c: v for c, v in by_col.items() if v}}
        new_md[f.name] = new[~drop].reset_index(drop=True)
    removed = pd.concat(removed_all, ignore_index=True) if removed_all else pd.DataFrame(columns=REMOVED_COLS)
    rep["earthquake_metadata"] = per_file
    rep["sac_headers"] = {"traces_checked": sum(v["traces_checked"] for v in sac_rep.values()),
                          "files_read": 3 * sum(v["traces_checked"] for v in sac_rep.values()),
                          "traces_with_a_file_of_another_station": sum(
                              v["traces_with_a_file_of_another_station"] for v in sac_rep.values())}

    # removed for want of an own-code label: each must be a second trace of its station in its event
    eq_all = pd.concat([read_text(f)[["source_id", "station_network_code", "station_code"]] for f in eq_files])
    kept = pd.concat([d[["source_id", "station_network_code", "station_code"]] for d in new_md.values()])
    kept_keys = set(zip(kept.source_id, kept.station_network_code, kept.station_code))
    r1 = removed[removed.reason.str.startswith("no label")]
    assert all(k in kept_keys for k in zip(r1.source_id, r1.station_network_code, r1.station_code)), \
        "a removed trace is the only trace of its station and event"
    dkey = ["source_id", "station_network_code", "station_code"]
    rep["removed_traces"] = {
        "count": len(removed),
        "by_reason": removed.reason.str.split(":").str[0].value_counts().to_dict(),
        "by_stream": (removed.station_network_code + "." + removed.station_code + ".." + removed.station_channel
                      ).value_counts().to_dict(),
        "by_split": removed.split.value_counts().to_dict(),
        "rows_in_event_station_pairs_with_two_traces_before": int(eq_all.duplicated(dkey, keep=False).sum()),
        "after": int(kept.duplicated(dkey, keep=False).sum())}

    # ---- 3. station fields: one position and region per station code
    pos = pd.concat([d[["station_code", *POS_COLS]] for d in new_md.values()]).drop_duplicates()
    assert pos.station_code.is_unique, "a station code has more than one position in the earthquake metadata"
    pos = pos.set_index("station_code")
    reg = pd.concat([d[["station_code", "station_region"]] for d in new_md.values()])
    reg = reg[reg.station_region != ""].drop_duplicates()
    one_region = reg[~reg.station_code.duplicated(keep=False)].set_index("station_code").station_region
    rep["stations"] = {"codes": int(len(pos)), "codes_with_one_region": int(len(one_region)),
                       "codes_with_several_regions": sorted(reg.station_code[reg.station_code.duplicated()].unique())}
    eq_region = {}
    for name, d in new_md.items():
        want = d.station_code.map(one_region)
        fix = (want.notna() & (d.station_region != want)).to_numpy()
        if fix.any():
            old = d.copy()
            d.loc[fix, "station_region"] = want[fix]
            cells += cell_log(name, d.trace_name_original.to_numpy()[fix], old[fix], d[fix], ["station_region"])
        eq_region[name] = {"rows": int(fix.sum()), "stations": sorted(d.station_code[fix].unique())}
    rep["stations"]["earthquake_rows_region_set"] = eq_region
    nz_files = sorted((src / "rose").glob("metadatanoise*.csv"))
    nz_in, new_nz, nz_rep = {}, {}, {}
    for f in nz_files:
        nz = read_text(f)
        assert nz.to_csv(index=False).encode() == f.read_bytes(), f"{f.name}: text round trip changes bytes"
        nz_in[f.name] = nz
        new = nz.copy()
        known = nz.station_code.isin(pos.index).to_numpy()
        p = pos.reindex(nz.station_code)
        fixpos = np.zeros(len(nz), bool)
        for c in POS_COLS:
            x = pd.to_numeric(nz[c], errors="coerce").to_numpy()
            y = pd.to_numeric(p[c], errors="coerce").to_numpy()
            fixpos |= known & ~(x == y)
        for c in POS_COLS:
            new.loc[fixpos, c] = p[c].to_numpy()[fixpos]
        want = nz.station_code.map(one_region)
        fixreg = (want.notna() & (nz.station_region != want)).to_numpy()
        new.loc[fixreg, "station_region"] = want[fixreg]
        ch = fixpos | fixreg
        if ch.any():
            cells += cell_log(f.name, nz.trace_name_original.to_numpy()[ch], nz[ch], new[ch],
                              [*POS_COLS, "station_region"])
        new_nz[f.name] = new
        nz_rep[f.name] = {"rows": len(nz), "rows_position_set": int(fixpos.sum()), "rows_region_set": int(fixreg.sum()),
                          "stations": sorted(nz.station_code[ch].unique())}
    rep["noise_metadata"] = nz_rep

    # ---- 4. StationXML archive from the build's station folder
    used = set()
    for d in list(new_md.values()) + list(nz_in.values()):
        used |= set(zip(d.station_network_code, d.station_code))
    used |= {tuple(s.split(".")[:2]) for s in pk_new.station_id.unique()}
    with zipfile.ZipFile(src / "rose_stationxml.zip") as z:
        old = {n: z.read(n) for n in z.namelist() if n.endswith(".xml")}
    content, source = {}, {}
    for n, s in sorted(used):
        member = f"rose_stationxml/{n}/{s}.xml"
        if (sxdir / f"{n}_{s}.xml").is_file():
            content[member], source[member] = (sxdir / f"{n}_{s}.xml").read_bytes(), "station folder"
        elif member in old:
            content[member], source[member] = old[member], "old archive"
    missing = sorted(f"{n}.{s}" for n, s in used if f"rose_stationxml/{n}/{s}.xml" not in content)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for d in ["rose_stationxml/"] + sorted({m.rsplit("/", 1)[0] + "/" for m in content}):
            z.writestr(zipfile.ZipInfo(d, ZIP_TIME), b"")
        for m in sorted(content):
            zi = zipfile.ZipInfo(m, ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, content[m], compresslevel=9)
    by_src = pd.Series(source).value_counts().to_dict()
    rep["stationxml"] = {"codes_used": len(used), "files_written": len(content), "files_by_source": by_src,
                         "files_from_old_archive": sorted(m for m, v in source.items() if v == "old archive"),
                         "codes_without_file": missing, "old_archive_files": len(old),
                         "old_files_not_in_new": sorted(set(old) - set(content)),
                         "new_files_not_in_old": sorted(set(content) - set(old)),
                         "files_changed_from_old": sum(1 for m in content if m in old and old[m] != content[m])}

    # ---- 5. sensitivities against the new archive
    tab = epoch_table(content)
    sens_rep = {}
    for name, d in list(new_md.items()) + list(new_nz.items()):
        t = np.array([UTCDateTime(x).timestamp for x in d.trace_start_time])
        base = sid(d).to_numpy()
        fixed_rows = np.zeros(len(d), bool)
        old = d.copy()
        for comp in "ZNE":
            col = f"trace_sensitivity_{comp.lower()}"
            arch = lookup(tab, np.array([b + comp for b in base], dtype=object), t)
            m = pd.to_numeric(d[col], errors="coerce").to_numpy()
            fix = np.isfinite(m) & np.isfinite(arch) & (np.abs(arch - m) > 1e-6 * np.abs(m))
            d.loc[fix, col] = [repr(float(v)) for v in arch[fix]]
            fixed_rows |= fix
        if fixed_rows.any():
            cells += cell_log(name, d.trace_name_original.to_numpy()[fixed_rows], old[fixed_rows], d[fixed_rows],
                              SENS_COLS)
        sens_rep[name] = {"rows": int(fixed_rows.sum()),
                          "stations": sorted((d.station_network_code + "." + d.station_code)[fixed_rows].unique())}
    rep["sensitivities"] = {k: v for k, v in sens_rep.items() if v["rows"]}

    # ---- 7. noise windows without a response whose station file is from the build's station folder
    eqr = pd.concat([d[["station_network_code", "station_code", "station_channel", "trace_start_time",
                        *RESP_COLS]] for d in new_md.values()], ignore_index=True)
    eqr["_t"] = [UTCDateTime(x).timestamp for x in eqr.trace_start_time]
    fill_rep = {}
    for name, d in new_nz.items():
        cand = ((d.trace_status_physical == "missing_response") & (d.trace_sensitivity_z == "")
                & (d.trace_sensitivity_n == "") & (d.trace_sensitivity_e == "")).to_numpy()
        cand = cand & np.array([source.get(f"rose_stationxml/{n}/{s}.xml") == "station folder"
                          for n, s in zip(d.station_network_code, d.station_code)])
        filled, old = [], d.copy()
        for i in np.flatnonzero(cand):
            r = d.iloc[i]
            t = UTCDateTime(r.trace_start_time).timestamp
            base = f"{r.station_network_code}.{r.station_code}.{r.station_location_code}.{r.station_channel}"
            vals = [lookup(tab, np.array([base + c], dtype=object), np.array([t]))[0] for c in "ZNE"]
            if not all(np.isfinite(vals)):
                continue
            e = eqr[(eqr.station_network_code == r.station_network_code) & (eqr.station_code == r.station_code)
                    & (eqr.station_channel == r.station_channel)]
            if e.empty:
                continue
            near = e.iloc[int(np.argmin(np.abs(e._t.to_numpy() - t)))]
            ev = [pd.to_numeric(near[c], errors="coerce") for c in SENS_COLS]
            if near.trace_status_physical != "ok" or not all(
                    np.isfinite(x) and abs(x - v) <= 1e-6 * abs(x) for x, v in zip(ev, vals)):
                continue
            for c, v in zip(SENS_COLS, vals):
                d.iat[i, d.columns.get_loc(c)] = repr(float(v))
            d.iat[i, d.columns.get_loc("trace_status_physical")] = "ok"
            d.iat[i, d.columns.get_loc("trace_missing_response_components")] = ""
            d.iat[i, d.columns.get_loc("trace_unit_physical")] = near.trace_unit_physical
            filled.append(i)
        if filled:
            idx = np.array(filled)
            cells += cell_log(name, d.trace_name_original.to_numpy()[idx], old.iloc[idx], d.iloc[idx], RESP_COLS)
        fill_rep[name] = {"candidates": int(cand.sum()), "filled": len(filled),
                          "windows": sorted(d.trace_name_original.iloc[filled]) if filled else []}
    rep["noise_response_filled"] = {k: v for k, v in fill_rep.items() if v["candidates"]}

    # ---- write the changed files, then the links
    changed = {"Enhanced_ROMPLUS_picks.csv": out / "Enhanced_ROMPLUS_picks.csv",
               "rose_stationxml.zip": out / "rose_stationxml.zip"}
    write_new(changed["Enhanced_ROMPLUS_picks.csv"], lambda p: pk_new.to_csv(p, index=False))
    write_new(changed["rose_stationxml.zip"], lambda p: p.write_bytes(buf.getvalue()))
    md_changed = {n: d for n, d in new_md.items()
                  if per_file[n]["rows_changed"] or per_file[n]["rows_removed"] or eq_region[n]["rows"]
                  or sens_rep[n]["rows"]}
    new_nz = {n: d for n, d in new_nz.items() if (d.to_numpy() != nz_in[n].to_numpy()).any()}
    for name, df in {**md_changed, **new_nz}.items():
        changed[name] = out / "rose" / name
        write_new(changed[name], lambda p, df=df: df.to_csv(p, index=False))
    write_new(out / CELLS, lambda p: pd.DataFrame(cells, columns=["file", "key", "column", "old", "new"]).to_csv(
        p, index=False))
    write_new(out / REMOVED, lambda p: removed.to_csv(p, index=False))
    skip = {str(Path("rose") / n) for n in {**md_changed, **new_nz}} | {
        "Enhanced_ROMPLUS_picks.csv", "rose_stationxml.zip", "SHA256SUMS", str(REPORT), str(CELLS), str(REMOVED)}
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
        sums.append(f"{sha256(changed[name]) if name in changed else h}  {name}")
    write_new(out / "SHA256SUMS", lambda p: p.write_text("\n".join(sums) + "\n"))

    # ---- checks of the written files
    chk = {}
    back = read_text(out / "Enhanced_ROMPLUS_picks.csv")
    other = [c for c in pk.columns if c != "final_snr"]
    chk["picks_same_rows_and_other_columns"] = bool(len(back) == len(pk)
                                                    and (back[other].to_numpy() == pk[other].to_numpy()).all())
    chk["picks_final_snr_cells_changed"] = int((back.final_snr.to_numpy() != pk.final_snr.to_numpy()).sum())
    allowed_eq = set(FIX_COLS) | {"station_region"} | set(SENS_COLS)
    eq_ok, outside_eq = True, {}
    for f in eq_files:
        bi = read_text(out / "rose" / f.name).set_index("trace_name_original")
        o = read_text(f).set_index("trace_name_original")
        gone = set(o.index) - set(bi.index)
        exp_gone = set(removed.trace_name_original[removed.file == f.name])
        oo = o.loc[bi.index]
        outside = [c for c in o.columns if c not in allowed_eq and (oo[c].to_numpy() != bi[c].to_numpy()).any()]
        outside_eq[f.name] = outside
        eq_ok &= gone == exp_gone and set(bi.index) <= set(o.index) and list(bi.columns) == list(o.columns) \
            and not outside
    chk["earthquake_metadata_only_fix_columns_changed_and_only_listed_rows_removed"] = bool(eq_ok)
    nz_ok = True
    for f in nz_files:
        b, o = read_text(out / "rose" / f.name), nz_in[f.name]
        outside = [c for c in o.columns if c not in POS_COLS + ["station_region"] + RESP_COLS
                   and (b[c].to_numpy() != o[c].to_numpy()).any()]
        nz_ok &= len(b) == len(o) and not outside
    chk["noise_metadata_only_station_fields_and_response_columns_changed"] = bool(nz_ok)
    with zipfile.ZipFile(out / "rose_stationxml.zip") as z:
        chk["zip_members_equal_their_source_files"] = sorted(n for n in z.namelist() if n.endswith(".xml")) == sorted(
            content) and all(z.read(m) == content[m] for m in content)
    chk["catalog_same_inode"] = os.stat(out / "Enhanced_ROMPLUS_catalog.csv").st_ino == os.stat(
        src / "Enhanced_ROMPLUS_catalog.csv").st_ino
    chk["sha256sums_lines"] = len(sums)
    rep["checks"] = chk
    rep["changed_files"] = sorted(changed)
    rep["linked_files"] = linked
    rep["cells_changed"] = len(cells)
    assert all(v for v in chk.values() if isinstance(v, bool)), (chk, outside_eq)
    write_new(out / REPORT, lambda p: p.write_text(json.dumps(rep, indent=1, default=str)))
    print(json.dumps({k: rep[k] for k in ("picks", "removed_traces", "sac_headers", "stations", "stationxml",
                                          "sensitivities", "noise_response_filled", "checks",
                                          "changed_files", "cells_changed")}, indent=1, default=str))


if __name__ == "__main__":
    main()
