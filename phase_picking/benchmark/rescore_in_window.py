#!/usr/bin/env python3
"""Rescore a RoSE picking table without the labels that lie outside their trace, from the stored pick files.

From toolkit v0.6.0 the RoSE passes (bench_pickers_rose.py, bench_redpan_rose.py, bench_joint_rose.py) leave out
a label whose ``trace_p_in_window`` / ``trace_s_in_window`` field is false: it lies before the start (or after the
end) of the trace, so no model can pick it. In data version 6 these are 105 P labels of the test split, 0.005 to
0.1 s before the trace start, and no S label. Earlier passes counted them as missed picks. This script turns
``rose_picking.csv`` of such an earlier pass into the table the new rule gives, without running the models again:

1. The pick files (``*.preds.csv`` of the pass, written with --dump-predictions) must reproduce the leaderboard
   true positives of the pass (``build_subset_tables.check_against_sweep``); the script stops otherwise.
2. The labels left out are those of the test split with a time and the in-window field false, read from the
   released metadata. Every model's pick files must hold each of them once.
3. For every model, phase and threshold of the table, the script stops if any left-out label is matched (then its
   residual would be in the MAE, median and IQR of the table). Otherwise it takes the left-out labels off the false
   negatives and computes precision, recall and F1 again (precision from the same false picks on the noise
   windows). The input table must count every left-out label (true positives plus false negatives equal to the
   labels of the pick files); a table of a pass with the new rule is refused.

The detection, noise and residual tables do not change: detection keeps both labels of a trace to define the
event window, and no left-out label is matched. With --manual-in and --manual-out the script also writes the
analyst-only table (rose_picking_manual_only.csv) as build_subset_tables.py writes it from pick files of a pass with
the new rule: its false picks on the noise windows are scaled by the analysts' share of the scored labels, and that
share grows when labels are left out. It first rebuilds the input table from all labels and stops unless that
equals --manual-in. A left-out label that is an analyst time stops the script.

    python rescore_in_window.py --eval-dir EVAL --rose-dir ROSE --table-in OLD/rose_picking.csv --table-out NEW.csv \
        [--manual-in OLD/rose_picking_manual_only.csv --manual-out NEW_manual_only.csv]

EVAL is the stage (a) output of that pass (bench_rose_full_sweep/, bench_redpan_rose_full/), ROSE the folder of
the released metadata files (metadata*.csv).
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import pandas as pd

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import build_subset_tables as bst  # noqa: E402

TOL = {"P": 0.5, "S": 1.0}


def line_end(path) -> str:
    """The line end of the input table, kept in the output."""
    return "\r\n" if b"\r\n" in Path(path).read_bytes() else "\n"


def left_out_labels(rose_dir: Path) -> set[tuple[str, str, str]]:
    files = sorted(glob.glob(str(rose_dir / "metadata20[12][0-9]*.csv")))
    if not files:
        raise SystemExit(f"no earthquake metadata (metadata{{year}}.csv) under {rose_dir}")
    cols = ["trace_name", "source_id", "split", "trace_p_arrival_time", "trace_s_arrival_time",
            "trace_p_in_window", "trace_s_in_window"]
    md = pd.concat([pd.read_csv(f, usecols=cols, dtype=str, keep_default_na=False) for f in files])
    te = md[md.split == "test"]
    out = set()
    for ph in ("P", "S"):
        t, w = f"trace_{ph.lower()}_arrival_time", f"trace_{ph.lower()}_in_window"
        x = te[(te[t] != "") & (te[w].str.strip().str.lower() == "false")]
        out |= {(s, n, ph) for s, n in zip(x.source_id, x.trace_name)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--rose-dir", required=True)
    ap.add_argument("--noise-run", default=None, help="default <eval-dir>/bench_noise_fp_rose")
    ap.add_argument("--table-in", required=True, help="rose_picking.csv of the pass of the pick files")
    ap.add_argument("--table-out", required=True)
    ap.add_argument("--manual-in", help="rose_picking_manual_only.csv of the same pass")
    ap.add_argument("--manual-out")
    args = ap.parse_args()
    bst.EVAL = Path(args.eval_dir)
    bst.NOISE_RUN = Path(args.noise_run) if args.noise_run else bst.EVAL / "bench_noise_fp_rose"
    out_path = Path(args.table_out)
    if out_path.resolve() == Path(args.table_in).resolve():
        raise SystemExit("--table-out must differ from --table-in")

    df = bst.load_preds()
    bst.check_against_sweep(df)
    drop = left_out_labels(Path(args.rose_dir))
    n_drop = {ph: sum(k[2] == ph for k in drop) for ph in "PS"}
    print(f"test labels outside their trace: P {n_drop['P']}, S {n_drop['S']}")
    df["drop"] = [(s, n, ph) in drop for s, n, ph in zip(df.source_id, df.trace_name, df.phase)]
    per_model = df[df["drop"]].groupby("model").size().reindex(df.model.unique(), fill_value=0)
    if not (per_model == len(drop)).all():
        raise SystemExit(f"the pick files do not hold every left-out label once per model: {per_model.to_dict()}")
    dropped = df[df["drop"]]
    if not (dropped.status == "repick").all():
        raise SystemExit("a left-out label is an analyst time: the analyst-only counts change too; run the passes "
                         "again with the new rule and use build_subset_tables.py")

    pk = pd.read_csv(args.table_in)
    text = list(csv.reader(open(args.table_in, newline="")))  # edited cell by cell: other cells keep their text
    assert text[0] == list(pk.columns) and len(text) == len(pk) + 1
    name = {v: k for k, v in bst.DISPLAY.items()}  # display name -> table name
    out = pk.copy()
    for m in sorted(df.model.unique()):
        tk = m if (pk.model == m).any() else name.get(m, m)
        if not (pk.model == tk).any():
            raise SystemExit(f"{m}: not in {args.table_in}")
        labels = df[df.model == m]
        for ph in ("P", "S"):
            x = labels[(labels.phase == ph) & labels["drop"]]
            n_all = int((labels.phase == ph).sum())
            for thr in sorted(pk.threshold.round(2).unique()):
                i = (out.model == tk) & (out.threshold.round(2) == thr)
                if i.sum() != 1:
                    raise SystemExit(f"{tk} {thr}: {int(i.sum())} rows in the table")
                tp, fn = (int(out.loc[i, f"{ph}_{c}"].iloc[0]) for c in ("true_pos", "false_neg"))
                if tp + fn != n_all:
                    raise SystemExit(f"{tk} {ph} {thr}: the table counts {tp + fn} labels, the pick files "
                                     f"{n_all}; is it a table of a pass with the new rule?")
                if not len(x):
                    continue
                hit = sum(bst.match(p, thr, TOL[ph]) is not None for p in x.preds)
                if hit:
                    raise SystemExit(f"{m} {ph} {thr}: {hit} left-out labels are matched; the residual "
                                     "columns would change, so run the passes again with the new rule")
                fn -= len(x)
                fp = float(out.loc[i, f"{ph}_false_pos_on_noise"].iloc[0])
                p = tp / (tp + fp) if tp + fp else 0.0
                r = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                j = int(i.to_numpy().nonzero()[0][0]) + 1
                for c, v in (("false_neg", fn), ("precision", p), ("recall", r), ("F1", f1)):
                    out.loc[i, f"{ph}_{c}"] = v if c == "false_neg" else round(v, 4)
                    text[j][text[0].index(f"{ph}_{c}")] = str(v) if c == "false_neg" else f"{v:.4f}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        csv.writer(f, lineterminator=line_end(args.table_in)).writerows(text)
    a = pk[pk.threshold.round(2) == 0.3].set_index("model")
    b = out[out.threshold.round(2) == 0.3].set_index("model")
    print("threshold 0.3: P recall and F1 before -> after")
    for m in a.index:
        print(f"  {m:18s} recall {a.loc[m, 'P_recall']:.4f} -> {b.loc[m, 'P_recall']:.4f}; "
              f"F1 {a.loc[m, 'P_F1']:.4f} -> {b.loc[m, 'P_F1']:.4f}")
    print(f"written {out_path}")
    if args.manual_in:
        manual_only(df, args)


def manual_only(df, args):
    """The analyst-only table as build_subset_tables.py writes it, from all labels (check) and from the scored ones."""
    old = pd.read_csv(args.manual_in)

    def table(labels):
        rows = []
        for (thr, tl), part in old.groupby(["threshold", "tolerance_s"], sort=False):
            for ph in part.phase.unique():
                for m in part[part.phase == ph].model:
                    pm = m if (df.model == m).any() else {v: k for k, v in bst.DISPLAY.items()}.get(m, m)
                    all_labels = labels[(labels.model == pm) & (labels.phase == ph)]
                    sub = all_labels[all_labels.status == "manual"]
                    st = bst.stat(sub, thr, tl, pm, ph, with_fp=True,
                                  fp_scale=len(sub) / len(all_labels) if len(all_labels) else 1.0)
                    rows.append({
                        "model": m, "phase": ph, "threshold": thr, "tolerance_s": tl,
                        "n_manual": st["n"], "true_pos": st["tp"], "false_neg": st["n"] - st["tp"],
                        "false_pos_on_noise_scaled": round(st.get("fp_noise", float("nan")), 1),
                        "precision": round(st.get("precision", float("nan")), 4),
                        "recall": round(st["recall"], 4), "F1": round(st.get("f1", float("nan")), 4),
                        "mae_seconds": round(st["mae"], 4), "median_residual_s": round(st["median"], 4)})
        return pd.DataFrame(rows)[list(old.columns)]

    again = table(df)
    key = ["model", "phase", "threshold"]
    a, b = again.set_index(key).sort_index(), old.set_index(key).sort_index()
    if not (a.index.equals(b.index) and ((a - b).abs().fillna(0) < 1e-9).all().all()):
        raise SystemExit(f"{args.manual_in} is not rebuilt from these pick files with all labels")
    new = table(df[~df["drop"]])
    # the cells that do not change keep their text
    text = list(csv.reader(open(args.manual_in, newline="")))
    assert text[0] == list(old.columns) and len(text) == len(old) + 1
    n_cells = 0
    for j, (o, n) in enumerate(zip(old.itertuples(index=False), new.set_index(key).loc[
            list(zip(old.model, old.phase, old.threshold))].reset_index()[list(old.columns)].itertuples(index=False)), 1):
        for k, c in enumerate(old.columns):
            x, y = getattr(o, c), getattr(n, c)
            if isinstance(x, str) or x == y:
                continue
            # as pandas writes the rounded values in build_subset_tables.py
            text[j][k] = str(int(y)) if c in ("n_manual", "true_pos", "false_neg") else str(float(y))
            n_cells += 1
    with open(args.manual_out, "w", newline="") as f:
        csv.writer(f, lineterminator=line_end(args.manual_in)).writerows(text)
    print(f"analyst-only table rebuilt from all labels equals {args.manual_in}; with the scored labels "
          f"{n_cells} cells change; written {args.manual_out}")


if __name__ == "__main__":
    main()
