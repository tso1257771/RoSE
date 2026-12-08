"""Write the relocation product into the layout of the data record, as a new release folder.

Reads the release (ROSE_RELEASE) and the product of step 9 (catalog.csv, picks.csv in ROSE_RELOCATION_OUT),
and writes the folder --out, which must not exist:
  Enhanced_ROMPLUS_catalog.csv   catalog.csv, byte for byte
  Enhanced_ROMPLUS_picks.csv     picks.csv, byte for byte
  rose/metadata{chunk}.csv       the earthquake metadata, with the 17 columns that depend on the hypocentre
                                 taken from the product and every other column as in the input:
                                   trace_{p,s}_residual_s, trace_{p,s}_theoretical_time
                                       TRes and theo_arrival of the trace's pick of that phase, where the
                                       trace has that label
                                   path_back_azimuth_deg, path_ep_distance_km, path_hyp_distance_km
                                       back_azimuth, epi_dist, hyp_dist of the trace's P pick, else its S pick
                                   source_origin_time (time, with a space in place of the T), source_latitude_deg,
                                   source_longitude_deg, source_depth_km, source_catalog (source),
                                   source_gap_deg, source_tres_mae_s, source_tres_mad_s, source_nsta, source_npha
                                       the text of the catalogue row of the trace's event
  SHA256SUMS                     the input's lines, with new hashes for the changed files
  every other file               a hard link to the input's file: waveforms, noise metadata (no hypocentre
                                 fields), chunk list, StationXML archive and the input's build reports
  build/relocation_release.json  settings, counts and checks of this step

The trace's pick of a phase is the pick row of its event, stream (station_id) and phase with the highest
final SNR, then the earliest final time: the rule by which the release build chose the labels. Every label
of the input must equal the final_arrival of that row.

Checks before anything is written: the input metadata files read as text and written again give the same
bytes, and the input's own pick table and catalogue give the 17 columns of the input metadata. The text of
source_gap_deg, source_tres_mae_s and source_tres_mad_s is compared as numbers there, because data version 6
writes some of them without trailing zeros; the output copies the catalogue text.
Checks after writing: in each new metadata file only the 17 columns differ from the input, and the
product's pick table and catalogue keep the input's rows and the columns that do not depend on the
hypocentre.

Usage: 11_release.py --out DIR [--changed-only]
  --changed-only   write only the changed files, SHA256SUMS and the report (no hard links), for example to
                   check on another drive that the step run on its own output gives the same files
"""
import argparse
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

TRACE_COLS = {f"trace_{ph}_{col}": (ph, src) for ph in "ps"
              for col, src in (("residual_s", "TRes"), ("theoretical_time", "theo_arrival"))}
PATH_COLS = {"path_back_azimuth_deg": "back_azimuth", "path_ep_distance_km": "epi_dist",
             "path_hyp_distance_km": "hyp_dist"}
SOURCE_COLS = {"source_origin_time": "time", "source_latitude_deg": "latitude", "source_longitude_deg": "longitude",
               "source_depth_km": "depth", "source_catalog": "source", "source_gap_deg": "gap",
               "source_tres_mae_s": "TRes_MAE", "source_tres_mad_s": "TRes_MAD", "source_nsta": "Nsta",
               "source_npha": "Npha"}
HYPO_COLS = [*TRACE_COLS, *PATH_COLS, *SOURCE_COLS]
NUMBER_TEXT = ("source_gap_deg", "source_tres_mae_s", "source_tres_mad_s")
# pick table and catalogue columns that do not depend on the hypocentre
PICK_KEEP = ["event_index", "station_id", "station", "phase_hint", "manual_arrival", "final_arrival",
             "final_snr", "pick_source"]
CAT_KEEP = ["event_index", "raw_time", "raw_lat", "raw_lon", "raw_depth", "Nsta", "Npha", "ML_ROMPLUS",
            "Mw_ROMPLUS", "ML_NIEP", "Mw_NIEP"]
REPORT = Path("build") / "relocation_release.json"


def read_text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def labelled_picks(picks):
    """One pick row per event, stream and phase: the highest final SNR, then the earliest final time."""
    w = picks.assign(_snr=pd.to_numeric(picks.final_snr, errors="coerce").fillna(-np.inf),
                     _t=pd.to_datetime(picks.final_arrival, format="ISO8601"))
    w = w.sort_values(["event_index", "station_id", "phase_hint", "_snr", "_t"],
                      ascending=[True, True, True, False, True], kind="mergesort")
    w = w.drop_duplicates(["event_index", "station_id", "phase_hint"], keep="first")
    return w.drop(columns=["_snr", "_t"]).set_index(["event_index", "station_id", "phase_hint"])


def hypo_columns(md, dd, cat):
    """The 17 hypocentre columns (text) of the metadata rows md, from labelled picks dd and catalogue cat."""
    sid = md.station_network_code + "." + md.station_code + "." + md.station_location_code + "." + md.station_channel
    rows = {ph: dd.reindex(pd.MultiIndex.from_arrays([md.source_id, sid, pd.Series(ph, index=md.index)]))
            for ph in "ps"}
    out = pd.DataFrame(index=md.index)
    for ph in "ps":
        # only where the trace has the label: data version 6 leaves out a label taken from another
        # station's pick (build/alias_labels_not_written.csv), and its residual with it
        has = md[f"trace_{ph}_arrival_time"].to_numpy() != ""
        fa = rows[ph].final_arrival.fillna("").to_numpy()
        assert (fa[has] == md[f"trace_{ph}_arrival_time"].to_numpy()[has]).all(), \
            f"a {ph} label is not the final_arrival of its pick"
        for col, (p2, src) in TRACE_COLS.items():
            if p2 == ph:
                out[col] = np.where(has, rows[ph][src].fillna("").to_numpy(), "")
    use_p = rows["p"].final_arrival.notna().to_numpy()
    for col, src in PATH_COLS.items():
        out[col] = np.where(use_p, rows["p"][src].fillna("").to_numpy(), rows["s"][src].fillna("").to_numpy())
    e = cat.set_index("event_index").reindex(md.source_id)
    assert e.time.notna().all(), "a trace whose event is not in the catalogue"
    for col, src in SOURCE_COLS.items():
        out[col] = e[src].to_numpy()
    out["source_origin_time"] = out.source_origin_time.str.replace("T", " ", regex=False)
    return out


def same_values(a, b, col):
    """Rows where the text a equals b (numbers compared as numbers for NUMBER_TEXT)."""
    if col in NUMBER_TEXT:
        x, y = pd.to_numeric(pd.Series(a), errors="coerce"), pd.to_numeric(pd.Series(b), errors="coerce")
        return ((x == y) | (x.isna() & y.isna() & (pd.Series(a) == pd.Series(b)))).to_numpy()
    return np.asarray(a) == np.asarray(b)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="new release folder (must not exist)")
    ap.add_argument("--changed-only", action="store_true", help="no hard links: only the changed files")
    a = ap.parse_args()
    src, out = C.RELEASE.resolve(), Path(a.out).resolve()
    assert not out.exists(), f"{out} exists"
    assert out != src

    cat_in, pk_in = read_text(C.CATALOG), read_text(C.PICKS)
    cat_new, pk_new = read_text(C.OUT / "catalog.csv"), read_text(C.OUT / "picks.csv")
    assert len(pk_new) == len(pk_in) and (pk_new[PICK_KEEP].to_numpy() == pk_in[PICK_KEEP].to_numpy()).all()
    assert len(cat_new) == len(cat_in) and (cat_new[CAT_KEEP].to_numpy() == cat_in[CAT_KEEP].to_numpy()).all()
    dd_in, dd_new = labelled_picks(pk_in), labelled_picks(pk_new)

    files = sorted((src / "rose").glob("metadata[0-9]*.csv"))
    assert files
    report = {"input": src.name, "output": out.name, "changed_only": a.changed_only,
              "columns_replaced": HYPO_COLS, "files": {}}
    new_md = {}
    for f in files:
        md = read_text(f)
        assert md.to_csv(index=False).encode() == f.read_bytes(), f"{f.name}: text round trip changes bytes"
        rule = hypo_columns(md, dd_in, cat_in)
        bad = {c: int((~same_values(md[c].to_numpy(), rule[c].to_numpy(), c)).sum()) for c in HYPO_COLS}
        assert not any(bad.values()), f"{f.name}: the rules do not give the input columns: {bad}"
        new = md.copy()
        hc = hypo_columns(md, dd_new, cat_new)
        for c in HYPO_COLS:
            new[c] = hc[c].to_numpy()
        new_md[f.name] = new
        report["files"][f.name] = {"rows": len(md), "rows_changed_by_column": {
            c: int((md[c].to_numpy() != new[c].to_numpy()).sum()) for c in HYPO_COLS}}
    print(f"rules reproduce the {len(HYPO_COLS)} columns of {len(files)} input metadata files")

    # write: the changed files first, then the links
    changed = {"Enhanced_ROMPLUS_catalog.csv": out / "Enhanced_ROMPLUS_catalog.csv",
               "Enhanced_ROMPLUS_picks.csv": out / "Enhanced_ROMPLUS_picks.csv"}
    write_new(changed["Enhanced_ROMPLUS_catalog.csv"], lambda p: shutil.copyfile(C.OUT / "catalog.csv", p))
    write_new(changed["Enhanced_ROMPLUS_picks.csv"], lambda p: shutil.copyfile(C.OUT / "picks.csv", p))
    for name, df in new_md.items():
        changed[name] = out / "rose" / name
        write_new(changed[name], lambda p, df=df: df.to_csv(p, index=False))
    linked = 0
    if not a.changed_only:
        skip = {str(Path("rose") / n) for n in new_md} | {"Enhanced_ROMPLUS_catalog.csv",
                                                          "Enhanced_ROMPLUS_picks.csv", "SHA256SUMS", str(REPORT)}
        for p in sorted(src.rglob("*")):
            rel = p.relative_to(src)
            if p.is_dir() or str(rel) in skip:
                continue
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            os.link(p, out / rel)
            linked += 1

    sums = []
    for line in (src / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(None, 1)
        key = Path(name).name      # a line may give the bare name or rose/<name>
        sums.append(f"{sha256(changed[key]) if key in changed else h}  {name}")
    write_new(out / "SHA256SUMS", lambda p: p.write_text("\n".join(sums) + "\n"))

    # checks of the written files
    for name, df in new_md.items():
        back = read_text(changed[name])
        md = read_text(src / "rose" / name)
        assert list(back.columns) == list(md.columns) and len(back) == len(md)
        other = [c for c in md.columns if c not in HYPO_COLS]
        assert (back[other].to_numpy() == md[other].to_numpy()).all(), f"{name}: a column outside the 17 changed"
        assert (back[HYPO_COLS].to_numpy() == df[HYPO_COLS].to_numpy()).all()
    for p in changed.values():
        assert p.stat().st_nlink == 1, f"{p} is linked"
    report.update({
        "files_written": sorted(changed), "files_linked": linked,
        "picks": {"rows": len(pk_new), "columns": list(pk_new.columns),
                  "new_columns": [c for c in pk_new.columns if c not in pk_in.columns]},
        "catalog": {"rows": len(cat_new), "columns": list(cat_new.columns),
                    "new_columns": [c for c in cat_new.columns if c not in cat_in.columns],
                    "source": cat_new.source.value_counts().to_dict()},
        "traces": int(sum(len(d) for d in new_md.values())),
        "check_rules_reproduce_input": True, "check_only_hypocentre_columns_changed": True,
        "check_written_files_not_linked": True})
    write_new(out / REPORT, lambda p: C.write_json(p, report))
    print(f"wrote {len(changed)} files and linked {linked} into {out}")


if __name__ == "__main__":
    main()
