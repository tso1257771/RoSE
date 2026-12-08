"""Table 4 and the benchmark numbers of the text on subsets of the RoSE test labels.

Reads the picks of each model on the test traces, phase_picking/results/predictions/<model>.preds.csv.gz: one row
per model, test trace and phase, with every pick of that phase as [offset from the released label time (s),
probability]. The source depth, the label source and the label times come from the release. A label is matched as
in Table 3: of the picks at or above the threshold, the one closest to the label counts when it lies within the
tolerance (threshold 0.3, P 0.5 s, S 1.0 s). The 105 P labels before the start of their trace are left out, as in
Table 3. The script first checks that the picks give the true positives of rose_picking.csv at its six thresholds
and the F1 of Table 3. It then prints:
  Table 4   recall by released source depth, shallower than 60 km and 60 km or deeper.
  subsets   F1 without the flagged traces (rose_trace_flags.csv) and without the test traces of duplicate pairs
            that share a stream with the other event in another subset. The noise false positives of the full set
            are kept.
  analyst   recall against the analyst times. A pick's offset from the analyst time is its offset from the label
            plus (label time minus analyst time). Labels without an analyst time are left out.
"""
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from _common import CATALOG_CSV, RELEASE, RESULTS as RES, metadata_files

THR, TOL = 0.3, {"P": 0.5, "S": 1.0}
ORDER = ["RED-PAN-60s", "EQT-RoSE", "PhaseNet-RoSE", "EQT-instance", "PhaseNet-instance", "EQT-stead",
         "PhaseNet-stead", "EQT-ethz", "PhaseNet-ethz"]
DISPLAY = {"RED-PAN-60s": "RED-PAN", "EQT-instance": "EQT-INSTANCE", "EQT-ethz": "EQT-ETHZ", "EQT-stead": "EQT-STEAD",
           "PhaseNet-instance": "PhaseNet-INSTANCE", "PhaseNet-ethz": "PhaseNet-ETHZ", "PhaseNet-stead": "PhaseNet-STEAD"}


def match(preds, thr, tol):
    """Offset of the matched pick, or None."""
    cand = [(r, p) for r, p in preds if p >= thr]
    if not cand:
        return None
    r = min(cand, key=lambda x: abs(x[0]))[0]
    return r if abs(r) <= tol else None


def stat(sub, ph, col="preds", thr=THR, fp=None):
    res = [match(pr, thr, TOL[ph]) for pr in sub[col]]
    tp = [r for r in res if r is not None]
    n, ntp = len(res), len(tp)
    out = {"n": n, "tp": ntp, "recall": ntp / n if n else float("nan"),
           "mae": float(np.mean(np.abs(tp))) if tp else float("nan"),
           "median": float(np.median(tp)) if tp else float("nan")}
    if fp is not None:
        prec = ntp / (ntp + fp) if ntp + fp else float("nan")
        out["f1"] = 2 * prec * out["recall"] / (prec + out["recall"]) if ntp else 0.0
    return out


# ---------------------------------------------------------------- inputs
df = pd.concat([pd.read_csv(f, dtype={"source_id": str}) for f in sorted((RES / "predictions").glob("*.preds.csv.gz"))],
               ignore_index=True)
assert list(df.columns) == ["model", "trace_name", "source_id", "phase", "preds"], list(df.columns)
df["preds"] = df["preds"].apply(json.loads)
assert sorted(df.model.unique()) == sorted(ORDER), sorted(df.model.unique())
ref = pd.read_csv(RES / "rose_picking.csv").set_index(["model", "threshold"])

cols = ["trace_name", "trace_name_original", "source_id", "split", "trace_start_time", "trace_npts",
        "trace_sampling_rate_hz", "trace_p_arrival_time", "trace_s_arrival_time", "trace_p_manual_time",
        "trace_s_manual_time", "trace_p_in_window", "trace_s_in_window", "trace_p_status", "trace_s_status",
        "station_network_code", "station_code",
        "station_location_code", "station_channel"]
md = pd.concat([pd.read_csv(f, usecols=cols, dtype=str, keep_default_na=False) for f in metadata_files()],
               ignore_index=True)
md["stream"] = md.station_network_code + "." + md.station_code + "." + md.station_location_code + "." + md.station_channel
te = md[md.split == "test"].copy()
assert not te.duplicated(["source_id", "trace_name"]).any()


def ts(s):
    return pd.to_datetime(s.replace("", None), format="ISO8601", utc=True)


t0 = ts(te.trace_start_time)
t1 = t0 + pd.to_timedelta((pd.to_numeric(te.trace_npts) - 1) / pd.to_numeric(te.trace_sampling_rate_hz), unit="s")
depth = pd.read_csv(CATALOG_CSV, usecols=["event_index", "depth"]).set_index("event_index").depth
flagged = set(pd.read_csv(RELEASE / "rose_trace_flags.csv", dtype=str, keep_default_na=False).trace_name_original)

# test traces of duplicate pairs in different subsets that share a stream with the other event
doc = (Path(__file__).resolve().parents[1] / "docs" / "SEISBENCH_FORMAT.md").read_text()
pairs = re.findall(r"^\| `(\d{4}_\d{7})` \| `(\d{4}_\d{7})` \|", doc, flags=re.M)
assert len(pairs) == 45
ev_split = md.drop_duplicates("source_id").set_index("source_id").split
streams = md.groupby("source_id").stream.apply(set)
dup = set()
for a, b in pairs:
    for e, o in ((a, b), (b, a)):
        if ev_split.get(e) == "test" and ev_split.get(o) != "test":
            dup |= {(e, s) for s in streams.get(e, set()) & streams.get(o, set())}

long = []
for ph, c in (("P", "p"), ("S", "s")):
    long.append(pd.DataFrame({
        "source_id": te.source_id.values, "trace_name": te.trace_name.values, "phase": ph,
        "label": ts(te[f"trace_{c}_arrival_time"]).values, "analyst": ts(te[f"trace_{c}_manual_time"]).values,
        "status": te[f"trace_{c}_status"].values, "t0": t0.values, "t1": t1.values,
        "early": ((te[f"trace_{c}_arrival_time"] != "") & (te[f"trace_{c}_in_window"] == "False")).values,
        "deep": (te.source_id.map(depth) >= 60).values,
        "flagged": te.trace_name_original.isin(flagged).values,
        "dup": [(e, s) in dup for e, s in zip(te.source_id, te.stream)]}))
long = pd.concat(long, ignore_index=True)
assert te.source_id.map(depth).notna().all()
d = df.merge(long, on=["source_id", "trace_name", "phase"], how="left", validate="many_to_one")
assert d.label.notna().all(), "a pick row has no released label"
assert (d.groupby("model").size() == long.label.notna().sum()).all(), "a model has no row for some test labels"
m0 = d[d.model == ORDER[0]]
print(f"test traces {len(te):,}; labels per model P/S {int((m0.phase == 'P').sum()):,}/{int((m0.phase == 'S').sum()):,}; "
      f"P labels before the trace start {int(m0.early.sum())}; flagged test traces {int(te.trace_name_original.isin(flagged).sum()):,}; "
      f"test traces of duplicate pairs sharing a stream across subsets {len(dup)}")
assert int(m0.early.sum()) == 105
early_tp = {m: stat(d[(d.model == m) & d.early], "P")["tp"] for m in ORDER}
d = d[~d.early].copy()

# ---------------------------------------------------------------- check against the published table
fp = {}
for m in ORDER:
    for thr in sorted(ref.loc[m].index):
        for ph in "PS":
            s = stat(d[(d.model == m) & (d.phase == ph)], ph, thr=thr)
            r = ref.loc[(m, thr)]
            assert s["tp"] == r[f"{ph}_true_pos"] and s["n"] == r[f"{ph}_true_pos"] + r[f"{ph}_false_neg"], (m, thr, ph)
    for ph in "PS":
        fp[(m, ph)] = int(ref.loc[(m, THR), f"{ph}_false_pos_on_noise"])
        f1 = stat(d[(d.model == m) & (d.phase == ph)], ph, fp=fp[(m, ph)])["f1"]
        assert round(f1, 4) == ref.loc[(m, THR), f"{ph}_F1"], (m, ph, f1)
print(f"the picks give the true positives of rose_picking.csv for {len(ORDER)} models, P and S, "
      f"at {ref.loc[ORDER[0]].index.size} thresholds, and its F1 at {THR}")

# ---------------------------------------------------------------- Table 4
m0 = d[d.model == ORDER[0]]
for ph in "PS":
    print(f"{ph} labels: shallower than 60 km {int(((m0.phase == ph) & ~m0.deep).sum()):,}, "
          f"60 km or deeper {int(((m0.phase == ph) & m0.deep).sum()):,}")
print(f"\nTable 4: recall at {THR}, P shallower than 60 km, P 60 km or deeper, S shallower, S deeper")
for m in ORDER:
    x = d[d.model == m]
    cells = [stat(x[(x.phase == ph) & (x.deep == deep)], ph)["recall"] for ph in "PS" for deep in (False, True)]
    print(f"{DISPLAY.get(m, m):18s} " + " ".join(f"{v:.3f}" for v in cells))

# ---------------------------------------------------------------- subsets
print(f"\nF1 at {THR}, P and S: all labels (Table 3), without the flagged traces, without the duplicate pair traces")
chg = {"without the flagged traces": [], "without the duplicate pair traces": []}
for m in ORDER:
    x = d[d.model == m]
    row = []
    for ph in "PS":
        y = x[x.phase == ph]
        f_all = stat(y, ph, fp=fp[(m, ph)])["f1"]
        f_flag = stat(y[~y.flagged], ph, fp=fp[(m, ph)])["f1"]
        f_dup = stat(y[~y.dup], ph, fp=fp[(m, ph)])["f1"]
        chg["without the flagged traces"].append(f_flag - f_all)
        chg["without the duplicate pair traces"].append(f_dup - f_all)
        row.append((f_all, f_flag, f_dup))
    print(f"{DISPLAY.get(m, m):18s} " + "  ".join(f"{a:.3f} {b:.3f} {c:.3f}" for a, b, c in row)
          + f"  (P labels before the trace start matched: {early_tp[m]})")
for k, v in chg.items():
    big = max(abs(a) for a in v)
    print(f"F1 change {k}: min {min(v):+.4f}, max {max(v):+.4f}; every F1 changes by less than "
          f"{math.ceil(big * 1000) / 1000:.3f}")

# ---------------------------------------------------------------- analyst times
d["shift"] = (d.label - d.analyst).dt.total_seconds()
man = d[d.status == "manual"]
assert man.analyst.notna().all() and man["shift"].abs().max() < 1e-6
a = d[d.analyst.notna()].copy()
a["preds_a"] = [[(r + s, p) for r, p in pr] for pr, s in zip(a.preds, a["shift"])]
m0 = d[d.model == ORDER[0]]
rep = m0[(m0.status != "manual") & m0.analyst.notna()]
add = m0[(m0.status != "manual") & m0.analyst.isna()]
print(f"\nlabels added by RED-PAN (no analyst time), P/S {int((add.phase == 'P').sum()):,}/{int((add.phase == 'S').sum()):,}")
print(f"replaced labels with an analyst time, P/S {int((rep.phase == 'P').sum()):,}/{int((rep.phase == 'S').sum()):,}; "
      f"|label - analyst| median P/S {rep[rep.phase == 'P']['shift'].abs().median():.3f}/"
      f"{rep[rep.phase == 'S']['shift'].abs().median():.3f} s")
print(f"recall at {THR}: all labels, labels that keep the analyst time, all analyst times, replaced analyst times")
res = {}
for m in ORDER:
    x, y = d[d.model == m], a[a.model == m]
    for ph in "PS":
        res[(m, ph)] = (stat(x[x.phase == ph], ph), stat(x[(x.phase == ph) & (x.status == "manual")], ph),
                        stat(y[y.phase == ph], ph, "preds_a"), stat(y[(y.phase == ph) & (y.status != "manual")], ph, "preds_a"))
        print(f"{DISPLAY.get(m, m):18s} {ph} " + " ".join(f"{s['recall']:.3f}" for s in res[(m, ph)]))
n = {k: [res[(ORDER[0], ph)][k]["n"] for ph in "PS"] for k in (1, 2, 3)}
print(f"labels: keep the analyst time P/S {n[1][0]:,}/{n[1][1]:,}; all analyst times {n[2][0]:,}/{n[2][1]:,}; "
      f"replaced {n[3][0]:,}/{n[3][1]:,}")
for ph in "PS":
    dif = {m: res[(m, ph)][0]["recall"] - res[(m, ph)][1]["recall"] for m in ORDER}
    oth = [v for m, v in dif.items() if m != "RED-PAN-60s"]
    print(f"{ph}: recall on all labels minus recall on the labels that keep the analyst time: other eight "
          f"{min(oth):.3f} to {max(oth):.3f}, RED-PAN {dif['RED-PAN-60s']:.3f}")
    dif = {m: res[(m, ph)][0]["recall"] - res[(m, ph)][2]["recall"] for m in ORDER}
    oth = [v for m, v in dif.items() if m != "RED-PAN-60s"]
    print(f"{ph}: recall on all labels minus recall on all analyst times: other eight {min(oth):.3f} to "
          f"{max(oth):.3f}, RED-PAN {dif['RED-PAN-60s']:.3f}")
    order = sorted(ORDER, key=lambda m: -res[(m, ph)][2]["recall"])
    print("   by recall on all analyst times: "
          + ", ".join(f"{DISPLAY.get(m, m)} {res[(m, ph)][2]['recall']:.3f}" for m in order))
