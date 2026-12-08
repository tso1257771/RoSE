"""SNR of every phase label from the released traces (trace_p_snr_db, trace_s_snr_db of data version 8).

Callers: none import this file; 25_release_tables.py reads its output. It reads the release folder only (metadata
CSV as text, waveforms HDF5 opened read-only) and computes, for each label with trace_{p,s}_in_window True, the
value of rose.qc.label_snr_db on the released trace (3 x trace_npts counts, ZNE): mean removed, 1 Hz 4th order
Butterworth high-pass in one forward pass, RMS of the 5 s from the label sample over the RMS of the 5 s before it,
largest ratio of the components without a run of 100 or more equal samples in either window, in dB. A label
earlier than 10 s after the trace start or whose signal window passes the trace end gets no value.

Writes OUT/label_snr_{chunk}.csv for each chunk: trace_chunk, trace_name, phase, sample, snr_db (full precision,
empty when no value), reason (no_label, outside, window, no_component, not_finite or empty), n_components,
ratio_z, ratio_n, ratio_e, left_out_z, left_out_n, left_out_e. Chunks already written are skipped, so the step can
be resumed. --chunks limits the chunks (for a first test).

Usage: 24_label_snr.py --release DIR --out DIR [--chunks 2024b ...] [--workers 6]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rose.qc import label_snr_db  # noqa: E402

COLS = ["trace_name", "trace_chunk", "trace_npts", "trace_component_order", "trace_p_arrival_sample",
        "trace_s_arrival_sample", "trace_p_in_window", "trace_s_in_window"]


def parse_name(name):
    """Dataset, row and length of a SeisBench trace name ('bucket3$0,:3,:14280' or a dataset of its own)."""
    if "$" not in name:
        return name, None, None
    ds, rest = name.split("$")
    row, _, length = rest.split(",")
    return ds, int(row), int(length.lstrip(":"))


def job(args):
    hdf5, rows = args
    out = []
    with h5py.File(hdf5, "r") as h:
        data = h["data"]
        cache = {}
        for r in rows:
            ds, row, length = parse_name(r["trace_name"])
            if row is None:
                x = data[ds][()]
            else:
                if ds not in cache:
                    cache.clear()
                    cache[ds] = data[ds][()]
                x = cache[ds][row, :, :length]
            npts = int(r["trace_npts"])
            assert x.shape == (3, npts), (r["trace_name"], x.shape, npts)
            for ph in "ps":
                k = r[f"trace_{ph}_arrival_sample"]
                rec = {"trace_chunk": r["trace_chunk"], "trace_name": r["trace_name"], "phase": ph, "sample": k,
                       "snr_db": "", "reason": "", "n_components": 0,
                       "ratio_z": "", "ratio_n": "", "ratio_e": "", "left_out_z": "", "left_out_n": "", "left_out_e": ""}
                if k == "":
                    rec["reason"] = "no_label"
                elif r[f"trace_{ph}_in_window"] != "True":
                    rec["reason"] = "outside"
                else:
                    s = label_snr_db(x, int(k))
                    rec["reason"] = s["reason"]
                    rec["n_components"] = s["n_components"]
                    if s["reason"] == "":
                        rec["snr_db"] = repr(s["snr_db"])
                    for c, ratio, lo in zip("zne", s["ratios"], s["left_out"]):
                        rec[f"ratio_{c}"] = "" if np.isnan(ratio) else repr(float(ratio))
                        rec[f"left_out_{c}"] = lo
                out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunks", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rose = a.release / "rose" if (a.release / "rose" / "chunks").is_file() else a.release
    chunks = [line.strip() for line in (rose / "chunks").read_text().split() if line.strip()]
    chunks = [c for c in chunks if not c.startswith("noise")]
    if a.chunks:
        chunks = [c for c in chunks if c in a.chunks]
    for c in chunks:
        dst = a.out / f"label_snr_{c}.csv"
        if dst.exists():
            print(c, "exists, skipped", flush=True)
            continue
        t0 = time.time()
        md = pd.read_csv(rose / f"metadata{c}.csv", dtype=str, keep_default_na=False, usecols=COLS)
        assert (md.trace_component_order == "ZNE").all()
        md["ds"] = [parse_name(n)[0] for n in md.trace_name]
        hdf5 = str(rose / f"waveforms{c}.hdf5")
        groups = [g.to_dict("records") for _, g in md.groupby("ds", sort=False)]
        with Pool(a.workers) as pool:
            res = [x for part in pool.imap(job, [(hdf5, g) for g in groups]) for x in part]
        out = pd.DataFrame(res)
        order = {(n, p): i for i, (n, p) in enumerate((n, p) for n in md.trace_name for p in "ps")}
        out = out.iloc[np.argsort([order[(n, p)] for n, p in zip(out.trace_name, out.phase)])]
        assert len(out) == 2 * len(md)
        tmp = dst.with_suffix(".part")
        out.to_csv(tmp, index=False)
        tmp.rename(dst)
        v = pd.to_numeric(out.snr_db, errors="coerce")
        print(c, len(md), "traces", "reasons", out.groupby(["phase", "reason"]).size().to_dict(),
              "median dB", {p: round(float(v[out.phase == p].median()), 2) for p in "ps"},
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
