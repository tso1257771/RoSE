"""Recompute the numbers of the manuscript text.

Reads the event table and pick table of the release, the released earthquake and noise metadata and
StationXML archive, and the toolkit benchmark result tables. The pick residuals come from the pick table and
the origin times from the event table. Prints one line per number: key, value. Numbers read from a figure are
printed by the figure scripts, and the benchmark table by table03_benchmark.py.

    python text_numbers.py > outputs/paper/text_numbers.out
"""
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from _common import CATALOG_CSV, PICKS_CSV, RELEASE, RESULTS as RES, ROSE_DIR as ROSE, metadata_files


def out(key, val):
    print(f"{key}\t{val}")


# ---------------------------------------------------------------- catalog
cat = pd.read_csv(CATALOG_CSV)
cat["time"] = pd.to_datetime(cat["time"], format="ISO8601", utc=True)
d = cat["depth"]
out("events", len(cat))
out("years", f"{cat.time.dt.year.min()}-{cat.time.dt.year.max()}")
out("depth<60", int((d < 60).sum()))
out("depth<30", int((d < 30).sum()))
deep = d[d >= 60]
out("depth>=60 n", len(deep))
out("depth>=60 range", f"{deep.min():.2f}-{deep.max():.2f}")
out("depth>=60 median", round(deep.median(), 1))
out("depth>150", int((d > 150).sum()))
out("depth>180", int((d > 180).sum()))
crust = d[d < 60]
out("crustal 5-15 km share %", round(100 * ((crust >= 5) & (crust <= 15)).mean(), 1))
out("gap<180 share %", round(100 * (cat.gap < 180).mean(), 1))
yc = cat.time.dt.year.value_counts().sort_index()
out("events per year", yc.to_dict())
out("source counts", cat.source.value_counts().to_dict())
out("relocated events (source not bulletin)", int((cat.source != "bulletin").sum()))
for c in ["ML_ROMPLUS", "Mw_ROMPLUS", "ML_NIEP", "Mw_NIEP"]:
    out(f"{c} n", int(cat[c].notna().sum()))
both_ml = cat.ML_ROMPLUS.notna() & cat.ML_NIEP.notna()
out("ML both n", int(both_ml.sum()))
out("ML equal n", int((np.isclose(cat.ML_ROMPLUS, cat.ML_NIEP) & both_ml).sum()))
out("ML |diff|>0.1 n", int(((cat.ML_ROMPLUS - cat.ML_NIEP).abs() > 0.1 + 1e-9).sum()))
both_mw = cat.Mw_ROMPLUS.notna() & cat.Mw_NIEP.notna()
dmw = (cat.Mw_NIEP - cat.Mw_ROMPLUS)[both_mw]
out("Mw both n", int(both_mw.sum()))
out("Mw NIEP-ROMPLUS median", round(dmw.median(), 3))
out("Mw |NIEP-ROMPLUS| median", round(dmw.abs().median(), 3))
out("Mw |NIEP-ROMPLUS| max", round(dmw.abs().max(), 3))
out("ROMPLUS ML==Mw n", int(np.isclose(cat.ML_ROMPLUS, cat.Mw_ROMPLUS).sum()))
out("NIEP ML only (no ROMPLUS ML) n", int((cat.ML_ROMPLUS.isna() & cat.ML_NIEP.notna()).sum()))
out("no magnitude n", int((cat.ML_ROMPLUS.isna() & cat.ML_NIEP.isna()).sum()))
nv = cat.Mw_NIEP.notna()
out("Mw_NIEP years", f"{cat.time[nv].dt.year.min()}-{cat.time[nv].dt.year.max()}")
out("events with a hypoDD / ADLoc solution", (int(cat.time_hypoDD.notna().sum()), int(cat.time_ADLoc.notna().sum())))
out("ADLoc depth at a limit", int((cat.depth_at_limit_ADLoc == 1).sum()))
out("bulletin depth fixed", int((cat.raw_depth_fixed == 1).sum()))
out("bulletin errors empty (events)", int(cat.raw_time_err.isna().sum()))
for _m in ("hypoDD", "ADLoc"):
    _a = cat[cat.source == _m]
    out(f"{_m} adopted: errors median ERH/ERZ/ERT",
        tuple(round(float(_a[f"{e}_{_m}"].median()), 2) for e in ("ERH", "ERZ", "ERT")))
out("ADLoc adopted with ERH above 10 km / 2.7955 (the HypoDD limit as one standard error)",
    int((cat[cat.source == "ADLoc"].ERH_ADLoc > 10 / 2.7955).sum()))
out("ADLoc adopted with the depth at a limit", int((cat[cat.source == "ADLoc"].depth_at_limit_ADLoc == 1).sum()))
out("max ML_ROMPLUS", cat.ML_ROMPLUS.max())

# ---------------------------------------------------------------- picks
pk = pd.read_csv(PICKS_CSV)
pk["phase"] = pk.phase_hint.str.upper()
out("picks", len(pk))
out("picks by phase", pk.phase.value_counts().to_dict())
an = pk.manual_arrival.notna()
out("analyst catalog picks", int(an.sum()))
out("analyst catalog by phase", pk[an].phase.value_counts().to_dict())
out("added picks (no analyst time)", int((~an).sum()))
out("added share of analyst %", round(100 * (~an).sum() / an.sum(), 2))
for ph in "PS":
    a = int((an & (pk.phase == ph)).sum())
    m = int((pk.phase == ph).sum())
    out(f"{ph} change %", round(100 * (m - a) / a, 2))
out("pick_source by phase", pk.groupby(["phase", "pick_source"]).size().to_dict())
# added picks that complete a pair at a stream with only the other analyst phase
key = ["event_index", "station_id"]
an_ph = pk[an].groupby(key).phase.agg(lambda s: "".join(sorted(set(s)))).rename("an_phases")
add = pk[~an].join(an_ph, on=key)
pairP = int(((add.phase == "P") & (add.an_phases == "S")).sum())
pairS = int(((add.phase == "S") & (add.an_phases == "P")).sum())
out("added P at analyst-S-only stream", pairP)
out("added S at analyst-P-only stream", pairS)
out("added completing pair", pairP + pairS)
out("added completing pair %", round(100 * (pairP + pairS) / (~an).sum(), 1))
# residual within 1 s, by source
for ph in "PS":
    for src in ["manual", "repick"]:
        r = pk[(pk.phase == ph) & (pk.pick_source == src)].TRes.dropna()
        out(f"{ph} {src} |TRes|<=1.0 %", round(100 * (r.abs() <= 1.0).mean(), 1))
pairs = pk.drop_duplicates(key)
epi = pairs.epi_dist
out("event-station pairs", len(pairs))
out("epi median km", round(epi.median(), 1))
out("epi >200 %", round(100 * (epi > 200).mean(), 2))
out("epi >500 n", int((epi > 500).sum()))
out("epi max km", round(epi.max(), 1))
out("hyp max km", round(pairs.hyp_dist.max(), 1))
baz = pairs.back_azimuth % 360
q = pd.cut(baz, [0, 90, 180, 270, 360], right=False).value_counts()
out("baz quadrant min-max", f"{q.min()}-{q.max()}")
b10 = pd.cut(baz, np.arange(0, 370, 10), right=False).value_counts()
out("baz 10deg min-max", f"{b10.min()}-{b10.max()}")
# residuals against the first arrivals of the relocation model by epicentral distance, events shallower than 60 km
_shallow = pk.event_index.map(cat.set_index("event_index").depth) < 60
_bins = pd.cut(pk.epi_dist, [0, 100, 200, 300, 600])
for ph in "PS":
    g = pk[_shallow & (pk.phase == ph)].groupby(_bins[_shallow & (pk.phase == ph)], observed=True).TRes
    out(f"{ph} depth<60 median TRes by epi 0-100-200-300-600 km", [round(v, 2) for v in g.median()])
    out(f"{ph} depth<60 picks with a residual by epi 0-100-200-300-600 km", g.count().tolist())

# ---------------------------------------------------------------- earthquake metadata
md = pd.concat([pd.read_csv(f, low_memory=False) for f in metadata_files()], ignore_index=True)
# the residual of each trace's P and S pick, from the pick table, which has one row per event, stream and phase
_sid = (md.station_network_code + "." + md.station_code + "."
        + md.station_location_code.fillna("").astype(str) + "." + md.station_channel)
assert not pk.duplicated(["event_index", "station_id", "phase_hint"]).any()
_dd = pk
tres = {}
for _ph in "ps":
    _tres = _dd[_dd.phase_hint.str.lower() == _ph].set_index(["event_index", "station_id"]).TRes
    tres[_ph] = pd.Series(pd.MultiIndex.from_arrays([md.source_id, _sid]).map(_tres), index=md.index)
out("metadata columns", md.shape[1])
out("traces", len(md))
out("trace events", md.source_id.nunique())
out("trace stations (net.sta)", (md.station_network_code + "." + md.station_code).nunique())
out("sampling rates", md.trace_sampling_rate_hz.unique().tolist())
ev_split = md.drop_duplicates("source_id").split.value_counts().to_dict()
out("events per split", ev_split)
out("traces per split", md.split.value_counts().to_dict())
n = md.trace_npts
out("npts min/max/median", f"{n.min()}/{n.max()}/{n.median()}")
out("seconds min/max/median", f"{n.min()/100:.1f}/{n.max()/100:.1f}/{n.median()/100:.1f}")

lab = {}
for ph in "ps":
    t = md[f"trace_{ph}_arrival_time"].notna()
    s = md[f"trace_{ph}_arrival_sample"]
    inside = s.notna() & (s >= 0) & (s < md.trace_npts)
    st = md[f"trace_{ph}_status"]
    out(f"{ph.upper()} in metadata", int(t.sum()))
    out(f"{ph.upper()} in metadata by status", st[t].value_counts().to_dict())
    out(f"{ph.upper()} inside trace", int(inside.sum()))
    out(f"{ph.upper()} inside by status", st[inside].value_counts().to_dict())
    out(f"{ph.upper()} before start (time, not inside)", int((t & ~inside).sum()))
    out(f"{ph.upper()} time but empty sample", int((t & s.isna()).sum()))
    out(f"{ph.upper()} in_window false with time", int((t & ~md[f"trace_{ph}_in_window"].astype(bool)).sum()))
    lab[ph] = (inside, st)
inside_all = int(lab["p"][0].sum() + lab["s"][0].sum())
rep_all = int((lab["p"][0] & (lab["p"][1] == "repick")).sum() + (lab["s"][0] & (lab["s"][1] == "repick")).sum())
out("labels inside", inside_all)
out("RED-PAN labels inside", rep_all)
out("RED-PAN share of labels inside %", round(100 * rep_all / inside_all, 3))  # 3: the text rounds it to 1
# Table 2 totals: picks in the waveform metadata by source, and pick table rows without a trace
tot_md = {k: int(sum((md[f"trace_{ph}_arrival_time"].notna() & (md[f"trace_{ph}_status"] == k)).sum()
                     for ph in "ps")) for k in ("manual", "repick")}
out("picks in metadata, all / analyst / RED-PAN", (sum(tot_md.values()), tot_md["manual"], tot_md["repick"]))
out("labels inside, analyst / RED-PAN", (inside_all - rep_all, rep_all))
out("pick table rows without a trace", len(pk) - sum(tot_md.values()))
# Sect. 3.1: residual of the released picks that have a trace
for ph in "ps":
    for src in ("manual", "repick"):
        r = tres[ph][md[f"trace_{ph}_status"] == src].dropna()
        out(f"{ph.upper()} {src} |residual|<=1.0 s, picks with a trace %", round(100 * (r.abs() <= 1.0).mean(), 1))
te = md.split == "test"
for ph in "ps":
    ins, st = lab[ph]
    out(f"test {ph.upper()} labels inside", int((ins & te).sum()))
    out(f"test {ph.upper()} RED-PAN inside", int((ins & te & (st == 'repick')).sum()))
t_ins = int((lab["p"][0] & te).sum() + (lab["s"][0] & te).sum())
t_rep = int(((lab["p"][0] & te & (lab["p"][1] == "repick")).sum()
             + (lab["s"][0] & te & (lab["s"][1] == "repick")).sum()))
out("test RED-PAN share %", round(100 * t_rep / t_ins, 2))
out("test traces with both phases inside", int((te & lab["p"][0] & lab["s"][0]).sum()))
out("test traces with both phases (time)", int((te & md.trace_p_arrival_time.notna() & md.trace_s_arrival_time.notna()).sum()))

# window: 30 s before P, 90 s after S
st0 = pd.to_datetime(md.trace_start_time, format="ISO8601", utc=True)
end = st0 + pd.to_timedelta((md.trace_npts - 1) / 100, unit="s")
tp = pd.to_datetime(md.trace_p_arrival_time, format="ISO8601", utc=True)
ts = pd.to_datetime(md.trace_s_arrival_time, format="ISO8601", utc=True)
pre = (tp - st0).dt.total_seconds()
post = (end - ts).dt.total_seconds()
out("P traces starting 30 s before P %", round(100 * (pre.dropna().round(0) == 30).mean(), 1))
out("S traces ending 90 s after S %", round(100 * (post.dropna().round(0) == 90).mean(), 1))
org = md.source_id.map(cat.set_index("event_index").time)
dst = (st0 - org).dt.total_seconds()
out("start minus origin min/max s", f"{dst.min():.1f}/{dst.max():.1f}")
out("trace_status_physical", md.trace_status_physical.value_counts().to_dict())
out("missing response share %", round(100 * (md.trace_status_physical == 'missing_response').mean(), 2))
_bur = (md.station_code == "BURAR") & (md.station_channel == "BH")
out("RO.BURAR BH traces before 2017-10-05 (no response)", int((_bur & (md.trace_start_time < "2017-10-05")).sum()))
sm = md.source_magnitude
fromrom = np.isclose(sm, md.source_ml_romplus)
out("traces source_magnitude=ROMPLUS ML", int(fromrom.sum()))
out("traces source_magnitude=NIEP ML (no ROMPLUS)", int((sm.notna() & md.source_ml_romplus.isna()).sum()))
out("traces no magnitude", int(sm.isna().sum()))
out("events no magnitude (traces)", md[sm.isna()].source_id.nunique())
out("magnitude types", md.source_magnitude_type.value_counts(dropna=False).to_dict())
out("bands in traces", md.station_channel.value_counts().to_dict())
out("native sampling rates (traces)", md.trace_native_sampling_rate_hz.value_counts().sort_index().to_dict())
out("native rate not 100 Hz %", round(100 * (md.trace_native_sampling_rate_hz != 100).mean(), 1))
out("source_catalog", md.source_catalog.value_counts().to_dict())
out("splits", sorted(md.split.unique()))
for ph in "ps":
    out(f"{ph.upper()} label SNR with value", int(md[f"trace_{ph}_snr_db"].notna().sum()))
out("pick table repick_method", pk.repick_method.fillna("").value_counts().to_dict())
_rp = (pk.phase_hint.str.lower() == "p") & (pk.pick_source == "repick")
out("pick table RED-PAN P times by repick_method", pk[_rp].repick_method.fillna("").value_counts().to_dict())
out("metadata RED-PAN P times by trace_p_repick_method",
    md.loc[md.trace_p_status == "repick", "trace_p_repick_method"].fillna("").value_counts().to_dict())
for ph in "ps":
    v, s = md[f"trace_{ph}_snr_db"], md[f"trace_{ph}_arrival_sample"]
    t = md[f"trace_{ph}_arrival_time"].notna()
    edge = s.isna() | (s < 1000) | (s + 500 > md.trace_npts)
    out(f"{ph.upper()} label SNR without a value: all / before the start, in the first 10 s or the last 5 s / other",
        (int((t & v.isna()).sum()), int((t & v.isna() & edge).sum()), int((t & v.isna() & ~edge).sum())))
    ok = v.dropna()
    out(f"{ph.upper()} label SNR 95th percentile dB, share above 40 dB %, share below 0 dB %",
        (round(float(ok.quantile(0.95)), 1), round(float(100 * (ok > 40).mean()), 2), round(float(100 * (ok < 0).mean()), 2)))
out("traces by native rate and band", md.groupby(["trace_native_sampling_rate_hz", "station_channel"]).size().to_dict())

# ---------------------------------------------------------------- noise metadata
nz = pd.concat([pd.read_csv(f, low_memory=False) for f in metadata_files(noise=True)],
               ignore_index=True)
out("noise columns", nz.shape[1])
out("noise windows", len(nz))
out("noise npts", nz.trace_npts.unique().tolist())
out("noise per split", nz.split.value_counts().to_dict())
out("noise window position", nz.trace_window_position.value_counts().to_dict())
out("noise reference events", nz.trace_reference_event_id.nunique())
out("noise stations (net.sta)", (nz.station_network_code + "." + nz.station_code).nunique())
out("noise bands", nz.station_channel.value_counts().to_dict())
out("noise end to ref P s (min/median/max)",
    f"{nz.trace_end_to_reference_p_s.min():.1f}/{nz.trace_end_to_reference_p_s.median():.1f}/{nz.trace_end_to_reference_p_s.max():.1f}")
out("noise per year", nz.trace_chunk.value_counts().sort_index().to_dict())
mags = [c for c in nz.columns if "magn" in c or c.startswith("source_m")]
out("noise magnitude columns non-empty", {c: int(nz[c].notna().sum()) for c in mags})
_ev = [c for c in nz.columns[:68] if c.startswith(("source_", "path_", "trace_p_", "trace_s_"))]
out("noise: event, path and label columns with a value", {c: int(nz[c].notna().sum()) for c in _ev if nz[c].notna().any()})
out("noise: in_window values", {c: nz[c].value_counts(dropna=False).to_dict() for c in ("trace_p_in_window", "trace_s_in_window")})

# ---------------------------------------------------------------- response periods
ep = pd.read_csv(RELEASE / "rose_channel_epochs.csv", keep_default_na=False)
out("response periods", len(ep))
out("response periods by response", ep.response.value_counts().to_dict())
out("response periods by flag", ep.flag.value_counts().to_dict())
out("earthquake components on sensitivity-only periods",
    int(pd.to_numeric(ep.earthquake_components[ep.response == "sensitivity_only"]).sum()))
_with = pd.to_numeric(ep.earthquake_components)
out("earthquake components with a sensitivity, on periods with stages",
    (int(_with.sum()), int(_with[ep.response == "stages"].sum())))

# ---------------------------------------------------------------- files
sx = zipfile.ZipFile(RELEASE / "rose_stationxml.zip").namelist()
xml = [f for f in sx if f.endswith(".xml")]
out("stationxml files", len(xml))
out("stationxml stations (net/sta)", len({"/".join(Path(f).parts[-2:]) for f in xml}))
def gb(pat):
    return sum(p.stat().st_size for p in ROSE.glob(pat)) / 1e9


out("earthquake files GB", round(gb("waveforms20*.hdf5") + gb("metadata20*.csv"), 1))
out("noise files GB", round(gb("waveformsnoise*.hdf5") + gb("metadatanoise*.csv"), 1))

# ---------------------------------------------------------------- benchmark
rp = pd.read_csv(RES / "rose_picking.csv")
rp = rp[rp.threshold == 0.3].set_index("model")
rd = pd.read_csv(RES / "rose_detection.csv")
rd = rd[rd.threshold == 0.3].set_index("model")
def prf(tp, fn, fp):
    """Precision, recall and F1 from the counts (the 4-decimal columns, rounded again to 3, can be off by one)."""
    p, r = tp / (tp + fp), tp / (tp + fn)
    return p, r, 2 * p * r / (p + r)


for m in rp.index:
    r, d = rp.loc[m], rd.loc[m]
    vals = []
    for ph in "PS":
        vals += [*prf(r[f"{ph}_true_pos"], r[f"{ph}_false_neg"], r[f"{ph}_false_pos_on_noise"]),
                 r[f"{ph}_mae_seconds"], r[f"{ph}_median_residual_s"]]
    det = float("nan") if pd.isna(d.F1) else prf(d.true_pos, d.false_neg, d.false_pos)[2]
    out(f"bench {m}", " ".join(f"{v:.3f}" for v in vals)
        + f" det {det:.3f}" + f" n_event {int(r.n_event_traces)} noise {int(r.noise_n_traces)}")
nf = pd.read_csv(RES / "rose_noise_false_picks.csv")
nf = nf[nf.threshold == 0.3].set_index("model")
for m in nf.index:
    out(f"noise fp {m}", f"RoSE {100*nf.loc[m,'rose_window_fp_rate']:.1f}% (windows {nf.loc[m,'rose_windows']}, {nf.loc[m,'rose_window_s']} s)")

# ---------------------------------------------------------------- trace and noise windows
# trace windows relative to the analyst picks (the supplied event windows)
tpm = pd.to_datetime(md.trace_p_manual_time, format="ISO8601", utc=True)
tsm = pd.to_datetime(md.trace_s_manual_time, format="ISO8601", utc=True)
pre_m = (tpm - st0).dt.total_seconds().dropna()
post_m = (end - tsm).dt.total_seconds().dropna()
out("traces with analyst P", len(pre_m))
out("start 30 s before analyst P (0.05 s) %", round(100 * ((pre_m - 30).abs() <= 0.05).mean(), 1))
out("traces with analyst S", len(post_m))
out("end 90 s after analyst S (0.05 s) %", round(100 * ((post_m - 90).abs() <= 0.05).mean(), 1))
out("start 30 s before released P (0.2 s), % of traces with P",
    round(100 * pre.dropna().between(29.8, 30.2).mean(), 1))

# noise windows
nz["sta"] = nz.station_network_code + "." + nz.station_code
te_nz = nz[nz.split == "test"]
out("noise test windows", len(te_nz))
out("noise test reference events", te_nz.trace_reference_event_id.nunique())
out("noise test window position", te_nz.trace_window_position.value_counts().to_dict())
out("noise HH share %", round(100 * (nz.station_channel == "HH").mean(), 1))
out("earthquake HH share %", round(100 * (md.station_channel == "HH").mean(), 1))
out("noise BH share %", round(100 * (nz.station_channel == "BH").mean(), 1))
out("earthquake BH share %", round(100 * (md.station_channel == "BH").mean(), 1))
out("noise windows ending at the data end (end to ref P > 2.05 s)",
    int(((nz.trace_window_position == "last") & (nz.trace_end_to_reference_p_s > 2.05)).sum()))

# test traces that overlap in time a training or development trace of another event at the same stream
md["stream"] = (md.station_network_code + "." + md.station_code + "."
                + md.station_location_code.fillna("").astype(str) + "." + md.station_channel)
md["t0"], md["t1"] = st0, end
n_overlap = 0
for _, g in md.groupby("stream"):
    if not (g.split == "test").any():
        continue
    other = g[g.split != "test"]
    if other.empty:
        continue
    o0, o1, oid = other.t0.values, other.t1.values, other.source_id.values
    for r in g[g.split == "test"].itertuples():
        hit = (o0 < r.t1.to_datetime64()) & (o1 > r.t0.to_datetime64()) & (oid != r.source_id)
        n_overlap += bool(hit.any())
out("test traces overlapping a train or dev trace of another event", n_overlap)
out("  share of test traces %", round(100 * n_overlap / int(te.sum()), 1))

# duplicate event pairs listed in the toolkit docs
fmt = (Path(__file__).resolve().parents[1] / "docs" / "SEISBENCH_FORMAT.md").read_text()
pairs_doc = re.findall(r"^\| `(\d{4}_\d{7})` \| `(\d{4}_\d{7})` \|", fmt, flags=re.M)
assert len(pairs_doc) == 45, f"the docs table of duplicate pairs gives {len(pairs_doc)} pairs, not 45"
ev_split_map = md.drop_duplicates("source_id").set_index("source_id").split
cross = [(a, b) for a, b in pairs_doc if ev_split_map.get(a) != ev_split_map.get(b)]
out("duplicate pairs listed", len(pairs_doc))
out("duplicate pairs in different subsets", len(cross))
n_test_shared = 0
for a, b in cross:
    for x, y in ((a, b), (b, a)):
        if ev_split_map.get(x) == "test":
            sx = set(md.loc[md.source_id == x, "stream"])
            sy = set(md.loc[md.source_id == y, "stream"])
            n_test_shared += len(sx & sy)
out("test traces sharing a stream with the paired event in another subset", n_test_shared)
out("  share of test traces %", round(100 * n_test_shared / int(te.sum()), 2))
out("noise window position, all", nz.trace_window_position.value_counts().to_dict())
out("noise last windows ending 2 s before ref P (0.05 s)",
    int(((nz.trace_window_position == "last") & ((nz.trace_end_to_reference_p_s - 2).abs() <= 0.05)).sum()))
yr = cat.event_index.astype(str).str[:4]
out("ROMPLUS ML n in 2023, 2024", (int((cat.ML_ROMPLUS.notna() & (yr == "2023")).sum()),
                                   int((cat.ML_ROMPLUS.notna() & (yr == "2024")).sum())))
