# `phase_picking/` — phase pickers + detection on RoSE

Three published deep learning phase pickers for RoSE, the recipe that trained
two of them, and the benchmark that scores them with six baselines. Everything
here builds on the `rose` package and the SeisBench model API. It is not part
of the dataset.

```
phase_picking/
├── models/      ── the 3 published checkpoints + SHA256SUMS + per-model cards
│                   (loaded via `from rose import load_eqt_rose / load_phasenet_rose / load_redpan_tf60`)
├── results/     ── the pre-computed benchmark CSVs (the published numbers) + README
├── training/    ── fine-tune SeisBench EQT / PhaseNet on the RoSE training split
│                   (build_rose_split_index.py · train_eqt_rose.py · train_phasenet_rose.py · cloud/)
└── benchmark/   ── the benchmark pipeline: run_inference.py (a) + build_leaderboard.py (b)
                    + config.json + the bench_*/build_* stage scripts + data/ (pinned test indices)
                    + the standalone tools (bench_joint_rose.py · viz_models_rose.py)
```

- **Use a picker** on your own data: `from rose import load_eqt_rose, ...`
  (see `models/README.md`). `examples/03_picker_inference.py` is a runnable
  demo.
- **Retrain** EQT or PhaseNet on RoSE: `training/` (see the section "Training &
  benchmarking" of the top level README).
- **Rerun the benchmark**: `bash benchmark/regenerate_results.sh`. It needs the
  RoSE and STEAD test datasets (`benchmark/README.md`, `benchmark/data/README.md`).

The three pickers: **EQT-RoSE** / **PhaseNet-RoSE** (SeisBench EQTransformer /
PhaseNet fine-tuned on the RoSE training split from INSTANCE init) and
**RED-PAN-60s** (the published RED-PAN MTAN R2U-Net 60 s checkpoint
`REDPAN_60s_240107`, used as released). RED-PAN-60s was trained on Taiwan,
STEAD and INSTANCE data plus Romanian (RO) events with the same development and
test split as RoSE, so the RoSE test events were not in its training data.
`models/README.md` has the model cards and references, and `results/README.md`
the leaderboard tables.
