"""The tables of data version 8: the version 7 tables with the column changes of data version 8.

Callers: none import this file. Inputs: the version 7 release folder (read only), the 40 column event table of step
22, work/all_solutions_errors.csv of step 22 (depth_at_limit_ADLoc), the label SNR of step 24 and the native rates
of step 23. Every cell is handled as text, so a cell that no rule below names keeps its bytes; the row order of
every file is kept. The step first checks that pandas writes each unchanged version 7 file back byte for byte, so
the dialect (comma, \\n, quotes only around cells with a comma) is that of version 7.

Rules (a name in brackets can be switched off with --skip NAME):

  event table   raw_az -> raw_smaj_az, TRes_MAD -> TRes_MedAE; depth_at_limit_ADLoc added (1/0, empty without an
                ADLoc solution); [source_bulletin] source ROMPLUS -> bulletin; [bulletin_missing] the bulletin's
                missing code -1 in raw_time_err, raw_smaj, raw_smin, raw_smaj_az, raw_depth_err -> empty; columns
                grouped: identity, adopted hypocentre, magnitudes, pick statistics, bulletin origin and its errors,
                ADLoc and its errors, hypoDD and its errors.
  pick table    repick_method added (aic where the RED-PAN P time was replaced by the AIC minimum, read from the
                value of final_snr: the AIC values were never rounded; redpan for the other repick rows; empty for
                manual rows and for the 3 repick rows whose value is empty since version 6, whose method the build
                record cannot show); [build_values] final_snr leaves the table (computed on the RED-PAN input slice,
                which the release does not contain), its values go to RECORDS/selection_snr.csv; without that
                switch final_snr -> selection_snr, and [selection_snr_empty] selection_snr empty where the label is
                earlier than the start of its released trace; [round] back_azimuth, epi_dist, hyp_dist to 3
                decimals; new column order.
  epochs        sample_rate -> sample_rate_hz; start_time, end_time without the trailing Z.
  trace flags   split val -> dev.
  metadata      [drop_columns] trace_completeness dropped (noise: also trace_screen_rule and
                trace_screen_pick_threshold, both constant, their value goes to the records); source_tres_mad_s ->
                source_tres_medae_s; trace_native_sampling_rate_hz added (step 23); trace_p_repick_method added
                (repick_method of the trace's P row); source_magnitude_author added (ROMPLUS where source_ml_romplus
                is filled, else NIEP where source_ml_niep is filled); split val -> dev; trace_start_time and
                trace_reference_p_time without Z; source_origin_time with T; [source_bulletin] source_catalog
                ROMPLUS -> bulletin; [snr] trace_p_snr_db, trace_s_snr_db from step 24 (dB, one decimal);
                [round] path_* to 3 decimals; noise source_nsta, source_npha -1 -> empty; [build_values] noise:
                the nine trace_screen_* picker maxima leave the table (computed on the 200 s record, of which the
                window is 100 s), their values go to RECORDS/noise_screen_scores.csv; one column order (noise: the
                earthquake columns, then the noise columns).

Writes OUT/ (the 37 changed files, nothing else), RECORDS/tables_v8.json (counts of changed cells per file and
column, checks) and RECORDS/ (selection_snr_emptied.csv, noise_constant_columns.json, and with [build_values]
selection_snr.csv and noise_screen_scores.csv, the version 7 values as text with their join keys).

Usage: 25_release_tables.py --v7 DIR --event-table FILE --solution-errors FILE --label-snr DIR --native-rates FILE
                            --out NEW_DIR --records DIR [--skip NAME ...]
"""
import argparse
import glob
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rose.qc import format_snr_db  # noqa: E402
from rose.schema import BUILD_RECORD_COLUMNS  # noqa: E402
from rose.schema import EPOCH_COLUMNS as EPOCH_COLS  # noqa: E402
from rose.schema import EVENT_COLUMNS as EVENT_COLS  # noqa: E402
from rose.schema import FLAG_COLUMNS  # noqa: E402
from rose.schema import METADATA_COLUMNS as MD_COLS  # noqa: E402
from rose.schema import NOISE_COLUMNS as NOISE_COLS  # noqa: E402
from rose.schema import PICK_COLUMNS as PICK_COLS  # noqa: E402
from rose.schema import TIME_PATTERN  # noqa: E402

SWITCHES = {"source_bulletin", "bulletin_missing", "selection_snr_empty", "round", "drop_columns", "snr", "build_values"}
SCREEN_COLS = BUILD_RECORD_COLUMNS["metadatanoise"]
EVENT_SHA = "d1d50173a12283f1"

BULLETIN_ERR = ["raw_time_err", "raw_smaj", "raw_smin", "raw_smaj_az", "raw_depth_err"]
TIME_RE = re.compile(TIME_PATTERN)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def to_text(df):
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue()


def roundtrip(path, df):
    assert to_text(df) == Path(path).read_text(), f"pandas does not write {path} back byte for byte"


def r3(s):
    return s.map(lambda t: "" if t == "" else format(float(t), ".3f"))


def stream(df, net, sta, loc, cha):
    return df[net] + "." + df[sta] + "." + df[loc] + "." + df[cha]


def changes(old, new, rename=None):
    """Changed cells per column, matched by name (rename maps old to new names)."""
    rename = rename or {}
    out = {}
    for c in old.columns:
        n = rename.get(c, c)
        if n in new.columns:
            k = int((old[c].to_numpy() != new[n].to_numpy()).sum())
            if k:
                out[n] = k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7", type=Path, required=True)
    ap.add_argument("--event-table", type=Path, required=True)
    ap.add_argument("--solution-errors", type=Path, required=True)
    ap.add_argument("--label-snr", type=Path, required=True)
    ap.add_argument("--native-rates", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    assert set(a.skip) <= SWITCHES, f"unknown switch: {set(a.skip) - SWITCHES}"
    on = lambda name: name not in a.skip  # noqa: E731
    assert not a.out.exists(), "--out must be a new folder"
    v7 = a.v7
    rep = {"skipped": sorted(a.skip), "files": {}}

    # ---------- event table
    assert hashlib.sha256(a.event_table.read_bytes()).hexdigest().startswith(EVENT_SHA), "not the step 22 table"
    ev = read(a.event_table)
    roundtrip(a.event_table, ev)
    assert len(ev) == 19230 and len(ev.columns) == 40
    old = ev.copy()
    ev = ev.rename(columns={"raw_az": "raw_smaj_az", "TRes_MAD": "TRes_MedAE"})
    se = pd.read_csv(a.solution_errors, dtype=str, keep_default_na=False).set_index("event_id")
    lim = se.depth_at_limit_ADLoc.reindex(ev.event_index)
    ev["depth_at_limit_ADLoc"] = np.where(ev.depth_ADLoc == "", "",
                                          np.where(lim.to_numpy() == "True", "1", "0"))
    assert (ev.depth_ADLoc != "").sum() == lim.isin(["True", "False"]).sum(), "depth flag missing for an ADLoc solution"
    flag = ev.depth_at_limit_ADLoc == "1"
    assert (flag == ((ev.ERZ_ADLoc == "") & (ev.ERH_ADLoc != ""))).all(), "depth flag differs from ERZ empty"
    dep = pd.to_numeric(ev.depth_ADLoc, errors="coerce")
    assert (flag == ((dep.sub(0).abs() <= 0.01) | (dep.sub(198).abs() <= 0.01))).all(), "depth flag not at 0/198 km"
    if on("bulletin_missing"):
        miss = {}
        for c in BULLETIN_ERR:
            m = pd.to_numeric(ev[c], errors="coerce") == -1
            miss[c] = sorted(ev.event_index[m])
            ev.loc[m, c] = ""
        rep["bulletin_missing_events"] = miss
    if on("source_bulletin"):
        ev["source"] = ev.source.replace("ROMPLUS", "bulletin")
    ev = ev[EVENT_COLS]
    rep["files"]["Enhanced_ROMPLUS_catalog.csv"] = {
        "rows": len(ev), "columns": len(ev.columns), "depth_at_limit_ADLoc": ev.depth_at_limit_ADLoc.value_counts().to_dict(),
        "changed_cells": changes(old, ev, {"raw_az": "raw_smaj_az", "TRes_MAD": "TRes_MedAE"})}

    # ---------- metadata (read first: the pick table needs the trace starts)
    v7rose = v7 / "rose" if (v7 / "rose" / "chunks").is_file() else v7
    eq_files = sorted(glob.glob(str(v7rose / "metadata20*.csv")))
    nz_files = sorted(glob.glob(str(v7rose / "metadatanoise*.csv")))
    eq = {Path(f).name: read(f) for f in eq_files}
    for f in eq_files:
        roundtrip(f, eq[Path(f).name])
    alleq = pd.concat(eq.values(), ignore_index=True)
    alleq["stream"] = stream(alleq, "station_network_code", "station_code", "station_location_code", "station_channel")
    key = alleq.source_id + "|" + alleq.stream
    assert key.is_unique, "two traces of one event and stream"
    start = pd.Series(pd.to_datetime(alleq.trace_start_time.str.rstrip("Z")).to_numpy(), index=key)

    # ---------- pick table
    pk = read(v7 / "Enhanced_ROMPLUS_picks.csv")
    roundtrip(v7 / "Enhanced_ROMPLUS_picks.csv", pk)
    old = pk.copy()
    long_ = pk.final_snr.str.contains(r"\.\d{3}")
    rep_rows = pk.pick_source == "repick"
    assert not (long_ & ~(rep_rows & (pk.phase_hint == "p"))).any(), "a long SNR outside the P repicks"
    pk["repick_method"] = np.select([long_, rep_rows & (pk.final_snr != ""), rep_rows], ["aic", "redpan", ""], "")
    pk = pk.rename(columns={"final_snr": "selection_snr"})
    pkey = pk.event_index + "|" + pk.station_id
    ts = start.reindex(pkey).to_numpy()
    has_trace = ~pd.isna(ts)
    before = has_trace & (pd.to_datetime(pk.final_arrival).to_numpy() < ts)
    emptied = pk[before & (pk.selection_snr != "")][["event_index", "station_id", "phase_hint", "final_arrival",
                                                       "selection_snr"]]
    if on("selection_snr_empty"):
        pk.loc[before, "selection_snr"] = ""
    if on("round"):
        for c in ("back_azimuth", "epi_dist", "hyp_dist"):
            pk[c] = r3(pk[c])
    selection = old[["event_index", "station_id", "phase_hint", "final_arrival", "pick_source"]].assign(
        repick_method=pk.repick_method, selection_snr=old.final_snr)
    pick_cols = PICK_COLS if on("build_values") else PICK_COLS[:7] + ["selection_snr"] + PICK_COLS[7:]
    pk = pk[pick_cols]
    rep["files"]["Enhanced_ROMPLUS_picks.csv"] = {
        "rows": len(pk), "repick_method": pk.repick_method.value_counts().to_dict(),
        "rows_with_a_released_trace": int(has_trace.sum()),
        "labels_before_trace_start": {"rows": int(before.sum()), "by_phase": pk[before].phase_hint.value_counts().to_dict(),
                                      "with_a_value": int(len(emptied))},
        "changed_cells": changes(old, pk, {"final_snr": "selection_snr"})}
    p_method = pk[(pk.phase_hint == "p") & (pk.station_id != "")].assign(k=lambda d: d.event_index + "|" + d.station_id)
    assert p_method.k.is_unique
    p_method = p_method.set_index("k")

    # ---------- epochs, flags
    epo = read(v7 / "rose_channel_epochs.csv")
    roundtrip(v7 / "rose_channel_epochs.csv", epo)
    old = epo.copy()
    epo = epo.rename(columns={"sample_rate": "sample_rate_hz"})
    for c in ("start_time", "end_time"):
        epo[c] = epo[c].str.replace(r"Z$", "", regex=True)
    epo = epo[EPOCH_COLS]
    rep["files"]["rose_channel_epochs.csv"] = {"rows": len(epo), "changed_cells": changes(old, epo, {"sample_rate": "sample_rate_hz"})}
    fl = read(v7 / "rose_trace_flags.csv")
    roundtrip(v7 / "rose_trace_flags.csv", fl)
    old = fl.copy()
    fl["split"] = fl.split.replace("val", "dev")
    assert list(fl.columns) == FLAG_COLUMNS
    rep["files"]["rose_trace_flags.csv"] = {"rows": len(fl), "changed_cells": changes(old, fl)}

    # ---------- label SNR, native rates
    snr = pd.concat([read(f) for f in sorted(glob.glob(str(a.label_snr / "label_snr_*.csv")))], ignore_index=True)
    snr = snr.set_index(["trace_chunk", "trace_name", "phase"])
    assert snr.index.is_unique and len(snr) == 2 * len(alleq)
    nr = read(a.native_rates).set_index(["kind", "trace_chunk", "trace_name"])
    assert nr.index.is_unique

    def common(md, kind):
        md = md.rename(columns={"source_tres_mad_s": "source_tres_medae_s"})
        if on("drop_columns"):
            md = md.drop(columns=["trace_completeness"])
        else:
            md = md.copy()
        md["split"] = md.split.replace("val", "dev")
        md["trace_start_time"] = md.trace_start_time.str.replace(r"Z$", "", regex=True)
        rate = nr.native_rate_hz.reindex(list(zip([kind] * len(md), md.trace_chunk, md.trace_name)))
        assert rate.notna().all() and (rate != "").all(), "a trace without a native rate"
        md["trace_native_sampling_rate_hz"] = rate.to_numpy()
        if on("round"):
            for c in ("path_ep_distance_km", "path_hyp_distance_km", "path_back_azimuth_deg"):
                md[c] = r3(md[c])
        return md

    a.out.mkdir(parents=True)
    (a.out / "rose").mkdir()
    cols_eq = MD_COLS if on("drop_columns") else MD_COLS[:10] + ["trace_completeness"] + MD_COLS[10:]
    for name, md in eq.items():
        old = md.copy()
        md = common(md, "earthquake")
        md["source_origin_time"] = md.source_origin_time.str.replace(" ", "T", regex=False)
        if on("source_bulletin"):
            md["source_catalog"] = md.source_catalog.replace("ROMPLUS", "bulletin")
        md["source_magnitude_author"] = np.select([md.source_ml_romplus != "", md.source_ml_niep != ""],
                                                  ["ROMPLUS", "NIEP"], "")
        k = md.source_id + "|" + stream(md, "station_network_code", "station_code", "station_location_code",
                                        "station_channel")
        meth = p_method.repick_method.reindex(k).fillna("")
        src = p_method.pick_source.reindex(k).fillna("")
        st = md.trace_p_status
        assert ((st == "") | (src.to_numpy() == st.to_numpy())).all(), f"{name}: P status differs from the pick table"
        md["trace_p_repick_method"] = np.where(st == "repick", meth.to_numpy(), "")
        if on("snr"):
            for ph in "ps":
                v = snr.snr_db.reindex(list(zip(md.trace_chunk, md.trace_name, [ph] * len(md))))
                md[f"trace_{ph}_snr_db"] = [format_snr_db(float(x)) if x != "" else "" for x in v]
        md = md[cols_eq]
        rep["files"][f"rose/{name}"] = {"rows": len(md), "changed_cells": changes(old, md, {"source_tres_mad_s": "source_tres_medae_s"})}
        (a.out / "rose" / name).write_text(to_text(md))

    constants = {}
    screens = []
    cols_nz = (cols_eq + NOISE_COLS + ([] if on("drop_columns") else ["trace_screen_rule", "trace_screen_pick_threshold"])
               + ([] if on("build_values") else SCREEN_COLS))
    for f in nz_files:
        name = Path(f).name
        md = read(f)
        roundtrip(f, md)
        old = md.copy()
        screens.append(md[["trace_chunk", "trace_name_original"] + SCREEN_COLS])
        for c in ("trace_completeness", "trace_screen_rule", "trace_screen_pick_threshold"):
            vals = md[c].unique().tolist()
            assert len(vals) == 1, f"{name}: {c} is not constant"
            constants.setdefault(c, set()).update(vals)
        if on("drop_columns"):
            md = md.drop(columns=["trace_screen_rule", "trace_screen_pick_threshold"])
        md = common(md, "noise")
        md["trace_reference_p_time"] = md.trace_reference_p_time.str.replace(r"Z$", "", regex=True)
        for c in ("source_nsta", "source_npha"):
            assert set(md[c]) <= {"-1", ""}
            md[c] = ""
        assert (md.trace_p_snr_db == "").all() and (md.trace_s_snr_db == "").all()
        md["trace_p_repick_method"] = ""
        md["source_magnitude_author"] = ""
        md = md[cols_nz]
        rep["files"][f"rose/{name}"] = {"rows": len(md), "changed_cells": changes(old, md, {"source_tres_mad_s": "source_tres_medae_s"})}
        (a.out / "rose" / name).write_text(to_text(md))

    # ---------- write the small tables and the records
    (a.out / "Enhanced_ROMPLUS_catalog.csv").write_text(to_text(ev))
    (a.out / "Enhanced_ROMPLUS_picks.csv").write_text(to_text(pk))
    (a.out / "rose_channel_epochs.csv").write_text(to_text(epo))
    (a.out / "rose_trace_flags.csv").write_text(to_text(fl))
    a.records.mkdir(parents=True, exist_ok=True)
    emptied.to_csv(a.records / "selection_snr_emptied.csv", index=False)
    (a.records / "noise_constant_columns.json").write_text(json.dumps({k: sorted(v) for k, v in constants.items()}, indent=1))
    if on("build_values"):
        (a.records / "selection_snr.csv").write_text(to_text(selection))
        screen = pd.concat(screens, ignore_index=True)
        assert screen.trace_name_original.is_unique
        (a.records / "noise_screen_scores.csv").write_text(to_text(screen))
        rep["build_values"] = {"selection_snr.csv": {"rows": len(selection), "with_a_value": int((selection.selection_snr != "").sum())},
                               "noise_screen_scores.csv": {"rows": len(screen), "columns": SCREEN_COLS}}

    # ---------- checks on what was written
    bad_time = {}
    for path in sorted(a.out.rglob("*.csv")):
        d = read(path)
        rel = str(path.relative_to(a.out))
        assert not d.isin(["nan", "None", "NaN"]).any().any(), f"{rel}: nan/None cell"
        if "split" in d.columns:
            assert not (d.split == "val").any(), f"{rel}: val left"
        for c in d.columns:
            if c in ("trace_start_time", "trace_reference_p_time", "start_time", "end_time", "time", "raw_time",
                     "time_ADLoc", "time_hypoDD", "final_arrival", "manual_arrival", "theo_arrival",
                     "source_origin_time", "source_origin_time_raw") or (c.startswith("trace_") and c.endswith("_time")):
                s = d[c][d[c] != ""]
                n = int((~s.str.match(TIME_RE)).sum())
                if n:
                    bad_time[f"{rel}:{c}"] = n
    assert not bad_time, f"time cells not in the format: {bad_time}"
    rep["noise_constant_columns"] = {k: [v[:60] for v in sorted(s)] for k, s in constants.items()}
    (a.records / "tables_v8.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "files"}, indent=1, default=str)[:3000])
    for k, v in rep["files"].items():
        if not k.startswith("rose/metadata"):
            print(k, v)


if __name__ == "__main__":
    main()
