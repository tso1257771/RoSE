"""Table 3: phase picking and detection on the RoSE test split, false positives on RoSE noise.

Event side (true positives, false negatives, residuals) from the benchmark
tables rose_picking.csv and rose_detection.csv (ROSE_RESULTS, default the
toolkit's phase_picking/results). False positives from the per-model counts of
the RoSE noise run (rose_noise_false_picks.csv): the middle 60 s (20-80 s) of
the test-split noise windows. The counts are not scaled. A P or S pick on a
noise window is a false positive pick, and a noise window with any pick is a
false detection. The tables are those of the benchmark on the test subset of
the release (the toolkit's phase_picking/results).

The toolkit's build_rose_final_benchmark.py scores rose_picking.csv and
rose_detection.csv with the same noise counts; the script stops if its
precision or F1 differs from theirs by more than their rounding.

    python table03_benchmark.py
"""
import pandas as pd

from _common import RESULTS

THR = 0.3
# row order of the table, name in the table, toolkit name, noise run file
MODELS = [
    ("PhaseNet-STEAD", "PhaseNet-stead", "phasenet_stead"),
    ("EQT-STEAD", "EQT-stead", "eqt_stead"),
    ("PhaseNet-INSTANCE", "PhaseNet-instance", "phasenet_instance"),
    ("EQT-INSTANCE", "EQT-instance", "eqt_instance"),
    ("PhaseNet-ETHZ", "PhaseNet-ethz", "phasenet_ethz"),
    ("EQT-ETHZ", "EQT-ethz", "eqt_ethz"),
    ("PhaseNet-RoSE", "PhaseNet-RoSE", "phasenet_rose"),
    ("EQT-RoSE", "EQT-RoSE", "eqt_rose"),
    ("RED-PAN", "RED-PAN-60s", "redpan"),
]


def f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def at_thr(df):
    return df[df.threshold.round(2) == THR].set_index("model")


def noise_counts(model):
    r = at_thr(pd.read_csv(RESULTS / "rose_noise_false_picks.csv")).loc[model]
    return {"n": int(r.rose_windows), "with_pick": int(r.rose_windows_with_pick),
            "P": int(r.rose_P_picks), "S": int(r.rose_S_picks)}


def build():
    pk = at_thr(pd.read_csv(RESULTS / "rose_picking.csv"))
    dt = at_thr(pd.read_csv(RESULTS / "rose_detection.csv"))
    rows = []
    for name, model, key in MODELS:
        e, d, nz = pk.loc[model], dt.loc[model], noise_counts(model)
        row = {"model": name, "toolkit": model, "noise_windows": nz["n"],
               "windows_with_pick": nz["with_pick"],
               "windows_with_pick_pct": 100 * nz["with_pick"] / nz["n"]}
        for ph in "PS":
            tp, fn, fp = int(e[f"{ph}_true_pos"]), int(e[f"{ph}_false_neg"]), nz[ph]
            prec, rec = tp / (tp + fp), tp / (tp + fn)
            row |= {f"{ph}_tp": tp, f"{ph}_fn": fn, f"{ph}_fp": fp,
                    f"{ph}_prec": prec, f"{ph}_rec": rec, f"{ph}_f1": f1(prec, rec),
                    f"{ph}_mae": e[f"{ph}_mae_seconds"], f"{ph}_med": e[f"{ph}_median_residual_s"]}
        if str(d.has_detection_head) == "True":
            tp, fn, fp = int(d.true_pos), int(d.false_neg), nz["with_pick"]
            prec, rec = tp / (tp + fp), tp / (tp + fn)
            row |= {"det_prec": prec, "det_rec": rec, "det_f1": f1(prec, rec)}
        rows.append(row)
    return pd.DataFrame(rows).set_index("model"), pk, dt


def check(tab, pk, dt):
    """Stop unless the values from the counts equal those of the toolkit tables (4 decimals there)."""
    worst = 0.0
    for name, model, _ in MODELS:
        if int(pk.loc[model, "noise_n_traces"]) != int(tab.loc[name, "noise_windows"]):
            raise SystemExit(f"{model}: rose_picking.csv was not scored on the RoSE noise windows "
                             f"({int(pk.loc[model, 'noise_n_traces'])} noise traces there, "
                             f"{int(tab.loc[name, 'noise_windows'])} windows in the noise run)")
        pairs = [(tab.loc[name, f"{ph}_{a}"], pk.loc[model, f"{ph}_{b}"])
                 for ph in "PS" for a, b in (("prec", "precision"), ("rec", "recall"), ("f1", "F1"))]
        if str(dt.loc[model, "has_detection_head"]) == "True":
            pairs += [(tab.loc[name, f"det_{a}"], dt.loc[model, b])
                      for a, b in (("prec", "precision"), ("rec", "recall"), ("f1", "F1"))]
        worst = max(worst, *(abs(mine - float(theirs)) for mine, theirs in pairs))
    if worst > 5.01e-5:
        raise SystemExit(f"values differ from rose_picking.csv / rose_detection.csv by {worst:.5f}")
    return worst


def latex(tab):
    def num(x, signed=False):
        if x != x:
            return "--"
        s = f"{x:.3f}"
        if signed:
            s = ("$+$" if x >= 0 else "$-$") + f"{abs(x):.3f}"
        return s
    lines = []
    for name, r in tab.iterrows():
        cells = [num(r.P_prec), num(r.P_rec), num(r.P_f1), num(r.P_mae), num(r.P_med, True),
                 num(r.S_prec), num(r.S_rec), num(r.S_f1), num(r.S_mae), num(r.S_med, True),
                 num(r.get("det_f1", float("nan"))), f"{r.windows_with_pick_pct:.1f}"]
        lines.append(f"{name:<18}& " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


def main():
    tab, pk, dt = build()
    worst = check(tab, pk, dt)
    print(f"threshold {THR}; RoSE noise windows: {int(tab.noise_windows.iloc[0])} x 60 s; "
          f"event traces: {int(pk.n_event_traces.iloc[0])}")
    print(latex(tab))
    print()
    cols = ["P_fp", "S_fp", "windows_with_pick", "windows_with_pick_pct", "P_f1", "S_f1", "det_f1"]
    print(tab[cols].round(4).to_string())
    # analyst labels only: recall does not depend on the noise set
    # from the counts, like build(): a difference of two 4-decimal recalls can be off in the 3rd decimal
    mo = pd.read_csv(RESULTS / "rose_picking_manual_only.csv")
    mo = mo[mo.threshold.round(2) == THR].assign(recall=lambda d: d.true_pos / (d.true_pos + d.false_neg))
    mo = mo.pivot(index="model", columns="phase", values="recall")
    print("\nrecall on all labels and on analyst labels only")
    for name, model, _ in MODELS:
        print(f"  {name:<18} P {tab.loc[name, 'P_rec']:.3f} -> {mo.loc[model, 'P']:.3f}"
              f"   S {tab.loc[name, 'S_rec']:.3f} -> {mo.loc[model, 'S']:.3f}")
    # values quoted in the text
    for ph in "PS":
        a = list(tab[f"{ph}_f1"].sort_values(ascending=False).index)
        print(f"  {ph} F1 order: {', '.join(a)}")
    mo_n = pd.read_csv(RESULTS / "rose_picking_manual_only.csv")
    mo_n = mo_n[mo_n.threshold.round(2) == THR]
    print(f"\nanalyst labels: {mo_n.groupby('phase').n_manual.first().to_dict()}")
    for ph in "PS":
        drop = pd.Series({name: tab.loc[name, f"{ph}_rec"] - mo.loc[model, ph]
                          for name, model, _ in MODELS})
        others = drop.drop("RED-PAN")
        print(f"  {ph} recall decrease: others {others.min():.3f} to {others.max():.3f}, "
              f"RED-PAN {drop['RED-PAN']:.3f}; highest analyst-label recall "
              f"{mo[ph].idxmax()} {mo[ph].max():.3f}")
    for ph in "PS":
        print(f"  {ph}: RED-PAN F1 minus PhaseNet-RoSE F1 "
              f"{tab.loc['RED-PAN', f'{ph}_f1'] - tab.loc['PhaseNet-RoSE', f'{ph}_f1']:.4f}; "
              f"PhaseNet-RoSE recall minus RED-PAN recall, all labels "
              f"{tab.loc['PhaseNet-RoSE', f'{ph}_rec'] - tab.loc['RED-PAN', f'{ph}_rec']:.3f}, "
              f"analyst labels {mo.loc['PhaseNet-RoSE', ph] - mo.loc['RED-PAN-60s', ph]:.3f}; "
              f"highest recall, all labels {tab[f'{ph}_rec'].idxmax()}")
    mae = mo_n.set_index(["model", "phase"]).mae_seconds
    print(f"  RED-PAN P MAE on analyst labels: {mae[('RED-PAN-60s', 'P')]:.3f} s "
          f"(all labels {tab.loc['RED-PAN', 'P_mae']:.3f} s)")
    print(f"\nlargest difference from rose_picking.csv and rose_detection.csv: {worst:.5f}")


if __name__ == "__main__":
    main()
