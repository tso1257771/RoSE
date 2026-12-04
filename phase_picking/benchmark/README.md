# `phase_picking/benchmark/` — how the published numbers are produced

Two stages:

- **(a) inference** — run every model on every test trace, match its picks to
  the catalogue picks, tally per-model results → `eval/`.
- **(b) leaderboard** — aggregate those tallies into the `phase_picking/results/*.csv` tables.

Two scripts + one config:

```bash
# everything lives in benchmark/config.json — override key fields on the CLI
python phase_picking/benchmark/run_inference.py                       # stage (a)  -> eval/
python phase_picking/benchmark/build_leaderboard.py --update-results  # stage (b)  -> phase_picking/results/*.csv

# or both at once:
bash phase_picking/benchmark/regenerate_results.sh                    # = run_inference.py + build_leaderboard.py --update-results
bash phase_picking/benchmark/regenerate_results.sh --num-test 200     # quick subset
```

`--num-test 0` (the config default) = full test pools (~hours on CPU);
`--num-test N` = a quick N-traces-per-pool subset (for the STEAD pools it takes
the first N, not a random sample). Run with a Python env that has `seisbench` +
`torch` + `tensorflow` (the last for RED-PAN-60s).

> **You must supply the two test datasets yourself — they are not in this repo.**
> - **RoSE** (SeisBench-format, ~13 GB for the test split, with the noise
>   chunks): download the RoSE bundle from Zenodo → `export ROSE_DATA_DIR=…` (or
>   set `rose_dir` in the config).
> - **STEAD** test set (`metadata.csv` + `metadata_noise.csv` + `waveforms/*.npy`
>   + `noise_waveforms/*.npy` — layout recipe in [`data/README.md`](data/README.md))
>   → `export STEAD_DIR=…` (or `stead_dir` in the config). Needed for the STEAD
>   leg only (`--skip-stead` runs the RoSE leg without it).
>
> Each pool is scored with its own noise. RoSE event labels are incomplete, so
> the RoSE false positives are counted on the noise windows of the RoSE test
> split only (unmatched picks on event traces are kept as a separate diagnostic
> column); the STEAD events are scored with the STEAD noise traces.
>
> The three RoSE-trained checkpoints come from `../models/`; the six off-the-shelf
> EQT / PhaseNet baselines are fetched by SeisBench's `from_pretrained` and cached
> under `~/.seisbench`.

## Config — `benchmark/config.json`

| field | meaning | default |
|---|---|---|
| `rose_dir` / `stead_dir` | dataset paths; `null` → `$ROSE_DATA_DIR` / `$STEAD_DIR` | `null` |
| `eval_dir` | where stage (a) writes per-model results | `eval` (gitignored) |
| `results_dir` | where `build_leaderboard.py --update-results` writes the CSVs | `results` |
| `models_dir` | the bundled checkpoints | `models` |
| `thresholds` | detection/pick threshold sweep (metrics computed at each) | `[0.05, 0.1, 0.2, 0.3, 0.5, 0.7]` |
| `display_threshold` | which threshold the printed leaderboard tables use | `0.3` |
| `num_test` | `0` = full pools; `N` = subset | `0` |
| `bandpass` | pre-inference Butterworth band-pass (Hz) | `[1.0, 45.0]` |
| `pytorch_model_ids` | the 8 PyTorch model ids to run | EQT/PhaseNet × {RoSE, instance, ethz, stead} |

Both stage scripts also take `--config FILE` and overrides: `--rose-dir`,
`--stead-dir`, `--eval-dir`, `--num-test` (run_inference), `--threshold`,
`--results-dir`, `--update-results` (build_leaderboard), `--skip-rose`,
`--skip-stead` — see `--help`.

A killed run can be started again with the same command: the three long
passes resume (`--resume`; the RoSE PyTorch pass reuses every finished
`<model>.json` with its pick file, the two RED-PAN passes their
`<model>.partial.json`). The RoSE passes also write one pick file per model,
`<model>.preds.csv`, with every pick near each labelled phase (residual and
peak value at full precision), its pick provenance (`manual` or `repick`) and
the source depth; `build_subset_tables.py --eval-dir eval` turns them into the
manual-only and depth-stratified tables (`--out-csv` writes the manual-only
table, published as `../results/rose_picking_manual_only.csv`). It first checks
that the pick files reproduce the leaderboard's true positives and stops if
not. A RED-PAN RoSE pass resumed from its partial file writes a pick file
without the traces before the restart; run that pass again without the partial
file (`eval/bench_redpan_rose_full/RED-PAN-60s.partial.json`) to complete it.

## What's in here

| file | role |
|---|---|
| **`run_inference.py`** | stage (a) — the one script you run for inference |
| **`build_leaderboard.py`** | stage (b) — the one script you run for the leaderboard |
| **`regenerate_results.sh`** | convenience wrapper: runs (a) then (b) `--update-results` |
| `config.json` | the config both stages read |
| `bench_pickers_rose.py` / `bench_redpan_rose.py` / `bench_noise_fp.py` / `bench_stead_test.py` | the inference *stage implementations* `run_inference.py` calls per (model, dataset) — not run directly |
| `build_rose_final_benchmark.py` / `build_rose_residual_stats.py` / `build_subset_tables.py` / `build_stead_full_benchmark.py` | the aggregation *stage implementations* `build_leaderboard.py` calls (each also prints its threshold-0.30 leaderboard table to stdout) |
| `_pipeline.py` | shared config-loading / subprocess helpers for the two stage scripts |
| `_classify.py` | runs SeisBench `classify` on one shared event loop; `classify()` itself starts a new loop and worker threads per call, which on a GPU leaks about 0.5 MB of host memory per trace |
| `export_rose_noise.py` | writes the RoSE noise windows of one split in the STEAD noise layout; `run_inference.py` runs it on the test split before `bench_noise_fp.py` |
| `build_test_indices.py` | regenerate the pinned `data/*_index.csv` |
| `data/` | the pinned test-set index CSVs (which traces make up each test set) |
| `bench_joint_rose.py` | standalone: picking metrics under detector-*gated* operation vs the un-gated baseline |
| `viz_models_rose.py` | standalone: record-section comparison plots |
| `rescore_in_window.py` | standalone: turns the RoSE picking and analyst-only tables of a pass made before v0.6.0 into those of the v0.6.0 rule (below), from its pick files, without running the models again |

**Labels outside the trace (v0.6.0).** The RoSE passes do not score a label whose `trace_p_in_window`
or `trace_s_in_window` field is false: it lies before the start (or after the end) of the trace, so no
model can pick it. In data version 6 these are 105 P labels of the test split, 0.005 to 0.1 s before the
trace start. Detection still uses both labels of a trace to define the event window. Passes of earlier
versions counted these labels as missed picks.

## RoSE noise windows

The RoSE false positives come from the 100-s noise windows of the RoSE test
split (13,316 in data version 6). `run_inference.py` exports the middle 60 s
(20–80 s) of each window in the STEAD noise layout to
`eval/rose_noise_test_60s/` (`export_rose_noise.py`, about 1 GB) and counts
the picks of all nine models on them into `eval/bench_noise_fp_rose/`
(`bench_noise_fp.py`). `build_rose_final_benchmark.py` and
`build_subset_tables.py` read that folder (`--noise-run` to use another) and
stop if a model is missing from it; the counts are not scaled.
`build_subset_tables.py` also stops unless the per-label pick files reproduce
the leaderboard's true positives for every model and phase.

The same steps by hand, for example to run the PyTorch models on a GPU:

```bash
python phase_picking/benchmark/export_rose_noise.py --rose-dir "$ROSE_DATA_DIR" \
    --out-dir phase_picking/benchmark/eval/rose_noise_test_60s
python phase_picking/benchmark/bench_noise_fp.py --noise-dir phase_picking/benchmark/eval/rose_noise_test_60s \
    --out-dir phase_picking/benchmark/eval/bench_noise_fp_rose
```

`bench_noise_fp.py` runs all nine models (`--models` for some of them);
RED-PAN-60s needs TensorFlow, and `--device cuda` runs the eight PyTorch models
on a GPU with TF32 off, so their probabilities match the CPU ones — run the two
groups as separate calls into the same `--out-dir` if one environment lacks
TensorFlow or CUDA.

The seven leaderboard CSVs and their human-readable tables are documented in
[`../results/README.md`](../results/README.md). For just *using* a published
picker on your own data you need none of this — `from rose import load_eqt_rose,
load_phasenet_rose, load_redpan_tf60` (see the top-level README and
[`../models/README.md`](../models/README.md)).
