"""Compute residual statistics for the RoSE phase-pick benchmark.

For each model and phase at one threshold, from the residuals (predicted minus
labelled time) of the matched (true-positive) picks, which the inference runs
keep as `residuals_s` in their <model>.json files:

  MAE      mean(|residual|)
  median   median(residual)
  std      standard deviation (population, over n)
  MAD      median(|residual - median(residual)|)
  RMSE     sqrt(mean(residual^2))
  IQR      75th minus 25th percentile (linear interpolation, as np.percentile)

All values in seconds.

Usage:
    python build_rose_residual_stats.py [--threshold 0.3]
"""
from __future__ import annotations

import argparse
import os
import csv
import json
from pathlib import Path

import numpy as np

DEFAULT_EVAL = Path(os.environ.get("ROSE_EVAL_DIR", "eval"))

MODELS = [
    "RED-PAN-60s",
    "EQT-RoSE", "PhaseNet-RoSE",
    "EQT-instance", "PhaseNet-instance",
    "EQT-ethz", "PhaseNet-ethz",
    "EQT-stead", "PhaseNet-stead",
]


def load_model_json(eval_dir: Path, model: str) -> dict | None:
    for sub in ("bench_rose_full_sweep", "bench_redpan_rose_full"):
        p = eval_dir / sub / f"{model}.json"
        if p.is_file():
            return json.loads(p.read_text())
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--threshold", default="0.3",
                    help="Probability threshold (one of: 0.05 0.1 0.2 0.3 0.5 0.7).")
    ap.add_argument("--out-csv", type=Path,
                    default=Path(os.environ.get("ROSE_EVAL_DIR", "eval")) / "bench_rose_residual_stats.csv")
    args = ap.parse_args()
    thr = float(args.threshold)

    out_rows = []
    for model in MODELS:
        d = load_model_json(args.eval_dir, model)
        if d is None:
            continue
        block = next((v for k, v in d.items() if float(k) == thr), None)
        if block is None:
            continue
        for phase in ("P", "S"):
            r = np.asarray(block[phase]["residuals_s"], dtype=np.float64)
            if r.size == 0:
                continue  # no matched picks at this threshold
            median = float(np.median(r))
            q25, q75 = np.percentile(r, [25, 75])
            out_rows.append({
                "model": model,
                "phase": phase,
                "threshold": str(thr),
                "n_matched": int(r.size),
                "MAE_seconds": f"{np.mean(np.abs(r)):.4f}",
                "median_residual_seconds": f"{median:+.4f}",
                "std_seconds": f"{np.std(r):.4f}",
                "MAD_seconds": f"{np.median(np.abs(r - median)):.4f}",
                "RMSE_seconds": f"{np.sqrt(np.mean(r ** 2)):.4f}",
                "IQR_seconds": f"{q75 - q25:.4f}",
            })

    _fields = [
        "model", "phase", "threshold", "n_matched", "MAE_seconds",
        "median_residual_seconds", "std_seconds", "MAD_seconds",
        "RMSE_seconds", "IQR_seconds",
    ]
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_fields)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    print(f"wrote {args.out_csv} ({len(out_rows)} rows)")
    if not out_rows:
        print("  (no model matched any picks at this threshold — empty table)")
        return

    print()
    print("=" * 106)
    print(f"  Pick-residual statistics at threshold = {thr}")
    print("  All values in seconds. Residual = predicted - true on matched (true-positive) picks.")
    print("=" * 106)
    print(f"  {'model':<22}{'phase':>5}{'n':>7}"
          f"{'MAE':>9}{'median':>9}{'std':>9}"
          f"{'MAD':>9}{'RMSE':>9}{'IQR':>9}")
    print("  " + "-" * 92)
    for r in out_rows:
        print(f"  {r['model']:<22}{r['phase']:>5}{r['n_matched']:>7}"
              f"{float(r['MAE_seconds']):>9.4f}"
              f"{float(r['median_residual_seconds']):>+9.4f}"
              f"{float(r['std_seconds']):>9.4f}"
              f"{float(r['MAD_seconds']):>9.4f}"
              f"{float(r['RMSE_seconds']):>9.4f}"
              f"{float(r['IQR_seconds']):>9.4f}")


if __name__ == "__main__":
    main()
