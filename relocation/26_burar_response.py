#!/usr/bin/env python
"""Step 26: no instrument response for RO.BURAR BH before 2017-10-05.

The station file describes the BH channel epochs of RO.BURAR from 2002-08-08 to 2017-10-05 with a response in
M/S**2 whose stages, relative to the sensitivity at 5 Hz, are 0.06 at 1 Hz and 0.23 at 2 Hz. In velocity this
response rises about 87 times from 1 to 5 Hz, so it is flat in neither velocity nor acceleration, as the named
sensor would be. Amplitudes converted with the sensitivity are about ten times below those of the other stations,
and amplitudes converted with the full response differ from them by a factor of about 25. The later BH channel
epochs of the station have no response in the release. This step applies the same rule to the earlier ones:

1. the <Response> of the RO.BURAR BH channel epochs that start before 2017-10-05 is removed from
   rose_stationxml.zip (the channel epochs and their sensor description stay);
2. the metadata rows of earthquake traces and noise windows that start on these epochs become missing_response:
   trace_status_physical = missing_response, trace_missing_response_components = E,N,Z, and empty
   trace_unit_physical and trace_sensitivity_z/n/e;
3. the rows of these channel epochs in rose_channel_epochs.csv lose unit, sensitivity and stages
   (response = none), count their components as without a sensitivity, and get the flag response_removed;
4. SHA256SUMS gets the new checksums of the changed files.

Waveforms, labels, picks, events and splits do not change.

Usage: 26_burar_response.py --release DIR --out DIR [--link]
--release is a complete release folder (SHA256SUMS, rose_stationxml.zip, rose_channel_epochs.csv, rose/). The
changed files are written into --out, which must not exist. With --link, the unchanged files are hard-linked into
--out, so that it is a complete release folder, and every line of its SHA256SUMS is checked.
"""
import argparse
import csv
import hashlib
import io
import os
import zipfile
from pathlib import Path

from obspy import UTCDateTime, read_inventory

STREAM = ("RO", "BURAR", "", "BH")
BEFORE = UTCDateTime(2017, 10, 5)
MEMBER = "rose_stationxml/RO/BURAR.xml"
SENS_COLS = ["trace_sensitivity_z", "trace_sensitivity_n", "trace_sensitivity_e"]
ZIP_TIME = (2026, 12, 8, 12, 0, 0)   # time stamp of the rewritten zip member, fixed so the archive bytes repeat


def sha(b):
    return hashlib.sha256(b).hexdigest()


def where(base, rel, name):
    """Path of a manifest name: the release lists the files of rose/ without the folder."""
    return base / name if (rel / name).exists() else base / "rose" / name


def write_csv(rows):
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue().encode("utf-8")


def read_csv(raw):
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
    assert write_csv(rows) == raw, "the CSV does not round-trip byte for byte"
    return rows


def drop_responses(raw):
    """The station file without the <Response> of the BH channel epochs that start before 2017-10-05."""
    inv = read_inventory(io.BytesIO(raw), format="STATIONXML")
    done = []
    for net in inv:
        for sta in net:
            for ch in sta:
                if (net.code, sta.code, ch.location_code, ch.code[:2]) != STREAM or ch.start_date >= BEFORE:
                    continue
                if ch.response is None:
                    continue
                s = ch.response.instrument_sensitivity
                done.append({"channel": ch.code, "start": str(ch.start_date), "sensitivity": float(s.value),
                             "unit": (s.input_units or "").upper(), "frequency": s.frequency})
                ch.response = None
    buf = io.BytesIO()
    inv.write(buf, format="STATIONXML")
    return buf.getvalue(), done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--link", action="store_true")
    a = ap.parse_args()
    rel, out = Path(a.release).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True)
    manifest = [ln.split(None, 1) for ln in (rel / "SHA256SUMS").read_text().splitlines()]
    new = {}

    # 1. station file
    zip_raw = (rel / "rose_stationxml.zip").read_bytes()
    with zipfile.ZipFile(io.BytesIO(zip_raw)) as z:
        infos = z.infolist()
        files = {i.filename: z.read(i.filename) for i in infos if not i.is_dir()}
    burar, done = drop_responses(files[MEMBER])
    assert sorted(d["channel"] for d in done) == ["BHE", "BHN", "BHZ"], done
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zo:
        for i in infos:
            changed = i.filename == MEMBER
            zi = zipfile.ZipInfo(i.filename, date_time=ZIP_TIME if changed else i.date_time)
            if i.is_dir():
                zi.external_attr = (0o40755 << 16) | 0x10
                zo.writestr(zi, b"")
            else:
                zi.external_attr = 0o100644 << 16
                zi.compress_type = zipfile.ZIP_DEFLATED
                zo.writestr(zi, burar if changed else files[i.filename])
    new["rose_stationxml.zip"] = zbuf.getvalue()
    with zipfile.ZipFile(io.BytesIO(new["rose_stationxml.zip"])) as z:
        assert all(z.read(m) == b for m, b in files.items() if m != MEMBER)
    for d in done:
        print(f"1. {'.'.join(STREAM[:3])}.{d['channel']} from {d['start']}: <Response> removed "
              f"(sensitivity {d['sensitivity']} counts per {d['unit']} at {d['frequency']} Hz)")
    starts = [UTCDateTime(d["start"]) for d in done]

    # 2. metadata rows
    counts = {"earthquake": 0, "noise": 0}
    for p in sorted((rel / "rose" if (rel / "rose" / "chunks").is_file() else rel).glob("metadata*.csv")):
        kind = "noise" if p.name.startswith("metadatanoise") else "earthquake"
        rows = read_csv(p.read_bytes())
        col = {c: k for k, c in enumerate(rows[0])}
        c_stream = [col[c] for c in ("station_network_code", "station_code", "station_location_code",
                                     "station_channel")]
        c_t, c_st, c_mc, c_un = (col[c] for c in ("trace_start_time", "trace_status_physical",
                                                  "trace_missing_response_components", "trace_unit_physical"))
        c_s = [col[c] for c in SENS_COLS]
        n = 0
        for r in rows[1:]:
            if tuple(r[k] for k in c_stream) != STREAM or UTCDateTime(r[c_t]) >= BEFORE:
                continue
            assert r[c_st] == "ok" and r[c_un] == "M/S**2" and all(r[k] for k in c_s), r[0]
            r[c_st], r[c_mc], r[c_un] = "missing_response", "E,N,Z", ""
            for k in c_s:
                r[k] = ""
            n += 1
        if n:
            new[p.name] = write_csv(rows)
            counts[kind] += n
            print(f"2. {p.name}: {n} rows missing_response")

    # 3. channel epochs list
    rows = read_csv((rel / "rose_channel_epochs.csv").read_bytes())
    col = {c: k for k, c in enumerate(rows[0])}
    changed = 0
    for r in rows[1:]:
        key = (r[col["network"]], r[col["station"]], r[col["location"]], r[col["channel"]][:2])
        if key != STREAM or not any(UTCDateTime(r[col["start_time"]]) == t for t in starts):
            continue
        for kind in ("earthquake", "noise"):
            with_s, without = col[f"{kind}_components"], col[f"{kind}_components_without_sensitivity"]
            assert int(r[with_s]) == counts[kind] and int(r[without]) == 0, r
            r[with_s], r[without] = "0", str(counts[kind])
        for c in ("input_unit", "sensitivity", "sensitivity_frequency_hz", "stages_from", "stages_over_sensitivity"):
            r[col[c]] = ""
        r[col["response"]], r[col["flag"]] = "none", "response_removed"
        changed += 1
    assert changed == 3, changed
    new["rose_channel_epochs.csv"] = write_csv(rows)
    print(f"3. rose_channel_epochs.csv: {changed} channel epochs response_removed "
          f"(earthquake traces {counts['earthquake']}, noise windows {counts['noise']})")

    # 4. manifest
    names = {name for _, name in manifest}
    assert set(new) <= names, set(new) - names
    lines = [f"{sha(new[name]) if name in new else h}  {name}" for h, name in manifest]
    new["SHA256SUMS"] = ("\n".join(lines) + "\n").encode()
    for name, b in new.items():
        dst = where(out, rel, name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b)
    print(f"4. SHA256SUMS: {len(new) - 1} of {len(manifest)} lines changed")

    if a.link:
        for _, name in manifest:
            if name not in new:
                dst = where(out, rel, name)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(where(rel, rel, name), dst)
        for h, name in (ln.split(None, 1) for ln in lines):
            with open(where(out, rel, name), "rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == h, name
        print(f"   {out}: complete release, {len(lines)} checksums verified")


if __name__ == "__main__":
    main()
