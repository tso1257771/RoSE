"""Native sampling rate of every released trace and noise window (trace_native_sampling_rate_hz, data version 8).

The build resampled every record to 100 Hz. The rate before that is the sampling rate in the header of the raw
miniSEED record of the trace: --raw-event-dir holds EVENT{year}/{event number}/ with one file per station and
channel (the stream is read from the header), --raw-noise-dir holds {reference event}/NET.STA.LOC.CHA.mseed. A trace
takes the rate when all header records of its network, station, location and band code give one rate. Where no raw
record is found, the rate of the channel response periods of the release (rose_channel_epochs.csv: network, station,
location, channel = station_channel + component letter, start_time <= trace_start_time < end_time or end_time
empty) is used. Raw records with more than one rate leave the trace empty. The step stops if the components of a
trace have different rates in the response periods.

Every trace with both rates is compared, and each stream whose raw rate differs from the response period rate is
listed (a check made on 2,000 random traces found 28 such traces, so the response periods cannot stand in for the
raw header).

Writes OUT/native_rates.csv (kind, trace_chunk, trace_name, native_rate_hz, rate_from: raw_header, epoch or empty,
epoch_rate_hz) and OUT/native_rates.json (counts, the streams that differ).

Usage: 23_native_rates.py --release DIR --raw-event-dir DIR --raw-noise-dir DIR --out DIR [--workers 12]
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import read

KEYS = ["station_network_code", "station_code", "station_location_code", "station_channel"]


def load_metadata(rose, pattern, ref):
    cols = ["trace_name", "trace_chunk", "trace_start_time", ref] + KEYS
    md = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=cols)
                    for f in sorted(glob.glob(str(rose / pattern)))], ignore_index=True)
    return md.rename(columns={ref: "event"})


def epoch_rates(md, ep):
    m = md.reset_index().merge(ep, left_on=KEYS, right_on=["network", "station", "location", "band"], how="inner")
    m = m[(m.t >= m.t0) & (m.t1.isna() | (m.t < m.t1))]
    g = m.groupby("index")
    n_rates = g.sample_rate.nunique()
    assert (n_rates == 1).all(), f"{int((n_rates > 1).sum())} traces whose components have different rates"
    n_rows, n_comp = g.size(), g.comp.nunique()
    assert (n_rows == n_comp).all(), "overlapping periods for one component"
    return g.sample_rate.first().astype(float), n_comp


def raw_rate(kind, row, raw_event, raw_noise):
    net, sta, loc, band = (row[k] for k in KEYS)
    if kind == "earthquake":
        year, num = row.event.split("_")
        files = glob.glob(os.path.join(raw_event, f"EVENT{year}", num, f"{sta.lower()}*.{band.lower()}?"))
    else:
        files = glob.glob(os.path.join(raw_noise, row.event, f"{net}.{sta}.{loc}.{band}?.mseed"))
    rates = set()
    for f in files:
        try:
            st = read(f, headonly=True)
        except Exception:
            continue
        for tr in st:
            s = tr.stats
            if (s.network, s.station, s.location, s.channel[:2]) == (net, sta, loc, band):
                rates.add(float(s.sampling_rate))
    return rates


def _raw_job(args):
    kind, rows, raw_event, raw_noise = args
    out = []
    for row in rows:
        out.append(sorted(raw_rate(kind, row, raw_event, raw_noise)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True, help="release folder (version 7: rose/ and the epochs)")
    ap.add_argument("--raw-event-dir", required=True)
    ap.add_argument("--raw-noise-dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ep = pd.read_csv(a.release / "rose_channel_epochs.csv", dtype=str, keep_default_na=False)
    rate_col = "sample_rate" if "sample_rate" in ep.columns else "sample_rate_hz"
    ep = ep.assign(band=ep.channel.str[:2], comp=ep.channel.str[2], sample_rate=ep[rate_col],
                   t0=pd.to_datetime(ep.start_time, utc=True),
                   t1=pd.to_datetime(ep.end_time.replace("", None), utc=True))
    ep = ep[["network", "station", "location", "band", "comp", "sample_rate", "t0", "t1"]]
    out, rep = [], {}
    for kind, pattern, ref in (("earthquake", "metadata20*.csv", "source_id"),
                               ("noise", "metadatanoise*.csv", "trace_reference_event_id")):
        md = load_metadata(a.release / "rose" if (a.release / "rose" / "chunks").is_file() else a.release, pattern, ref)
        md["t"] = pd.to_datetime(md.trace_start_time, utc=True)
        r, ncomp = epoch_rates(md, ep)
        md["epoch_rate_hz"] = r.reindex(md.index)
        rows = [pd.Series({k: md.at[i, k] for k in KEYS + ["event"]}) for i in md.index]
        step = 500
        jobs = [(kind, rows[j:j + step], a.raw_event_dir, a.raw_noise_dir) for j in range(0, len(rows), step)]
        with Pool(a.workers) as pool:
            raw = [x for part in pool.imap(_raw_job, jobs) for x in part]
        md["raw"] = raw
        n_raw = md.raw.str.len()
        md["native_rate_hz"] = np.where(n_raw == 1, [x[0] if len(x) == 1 else np.nan for x in raw],
                                        np.where(n_raw == 0, md.epoch_rate_hz, np.nan))
        md["rate_from"] = np.select([n_raw == 1, (n_raw == 0) & md.epoch_rate_hz.notna()], ["raw_header", "epoch"], "")
        both = (n_raw == 1) & md.epoch_rate_hz.notna()
        diff = md[both & (md.native_rate_hz != md.epoch_rate_hz)]
        stream = diff[KEYS].agg(".".join, axis=1)
        streams = (diff.assign(stream=stream).groupby(["stream", "epoch_rate_hz", "native_rate_hz"]).size()
                   .rename("traces").reset_index())
        multi = md[n_raw > 1]
        rep[kind] = {"traces": int(len(md)), "from_raw_header": int((md.rate_from == "raw_header").sum()),
                     "from_epoch": int((md.rate_from == "epoch").sum()),
                     "empty": int((md.rate_from == "").sum()),
                     "raw_with_more_than_one_rate": int(len(multi)),
                     "raw_and_epoch": int(both.sum()), "raw_differs_from_epoch": int(len(diff)),
                     "streams_that_differ": streams.to_dict(orient="records"),
                     "multi_rate_streams": multi[KEYS].agg(".".join, axis=1).value_counts().to_dict(),
                     "empty_streams": md[md.rate_from == ""][KEYS].agg(".".join, axis=1).value_counts().head(30).to_dict(),
                     "components_with_a_period": {int(k): int(v) for k, v in ncomp.value_counts().items()},
                     "by_rate": {str(k): int(v) for k, v in md.native_rate_hz.value_counts().sort_index().items()}}
        print(kind, {k: v for k, v in rep[kind].items() if k != "streams_that_differ"}, flush=True)
        out.append(md.assign(kind=kind)[["kind", "trace_chunk", "trace_name", "native_rate_hz", "rate_from",
                                         "epoch_rate_hz"]])
    res = pd.concat(out, ignore_index=True)
    for c in ("native_rate_hz", "epoch_rate_hz"):
        res[c] = [f"{v:.1f}" if pd.notna(v) else "" for v in res[c]]
    res.to_csv(a.out / "native_rates.csv", index=False)
    (a.out / "native_rates.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
