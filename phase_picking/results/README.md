# Pre-computed benchmark results

These CSVs are the benchmark numbers of the RoSE pickers. They cover nine
pickers: the three
checkpoints in `../models/` — **EQT-RoSE** and **PhaseNet-RoSE** (fine-tuned
from INSTANCE init on the RoSE training split and its noise windows) and
**RED-PAN-60s** (the published RED-PAN 60 s checkpoint `REDPAN_60s_240107`,
trained on Taiwan + STEAD + INSTANCE plus Romanian (RO) events with the same
development and test split as RoSE — see `../models/README.md`) — plus six
SeisBench baselines (EQT and PhaseNet with the `instance`, `ethz` and `stead` weights,
version 2 of each, the version `from_pretrained` returned when the tables were made).
The RoSE tables are computed on the test split of data version 6. Data versions
7 and 8 have the same traces, labels and split.

Each pool is scored with its own noise: the RoSE test traces with the 13 316
noise windows of the RoSE test split, and the STEAD events with the STEAD noise
traces. [Regenerating](#regenerating) gives the commands that produce the
tables.

## RoSE pool (32 821 event traces + 13 316 RoSE noise windows)

* `rose_picking.csv` — per model × threshold and phase: TP, FN, false
  positives on the noise windows, precision, recall, F1, and the MAE, median
  and IQR of the residuals of the matched picks; phase-identification accuracy;
  the noise windows with a pick; and the unmatched picks on event traces
  (`*_unmatched_on_event_trace_diagnostic`, not counted as false positives).
  *FP convention*: counted on the noise windows only. The RoSE labels are
  incomplete, so unlabelled aftershocks would otherwise count as FP.
  *Labels outside the trace*: a label whose `trace_p_in_window` or
  `trace_s_in_window` field is false lies before the start of its trace, so no
  model can pick it, and it is not scored. In the test split these are 105 P
  labels, all RED-PAN-60s repicks 0.005 to 0.1 s before the trace start, and no
  S label, so 29 899 P and 31 614 S labels are scored.
* `rose_detection.csv` — trace-level event-vs-noise detection per model ×
  threshold: the 28 797 test traces with both a P and an S label against the
  noise windows, an event trace counting as detected when the detection
  probability reaches the threshold anywhere in it and a noise window with any
  pick counting as a false detection (TP, FN,
  FP, TN, precision, recall, F1, Matthews correlation), and the detection-box
  IoU and start-time / end-time MAE. The boxes of the EQTransformer models
  are those taken at 0.05 whose peak reaches the threshold; those of
  RED-PAN-60s are taken again at each threshold, so above 0.05 its boxes are
  narrower and its IoU, start-time / end-time MAE and boxes per trace are not
  on the same footing as those of the EQTransformer models.
* `rose_noise_false_picks.csv` — per model × threshold, the noise windows
  with a pick, their P and S picks, and the picks per hour.
* `rose_residual_stats.csv` — at threshold 0.30, the residuals (predicted
  minus labelled time) of the matched picks: MAE, median, standard deviation,
  MAD (median absolute deviation from the median), RMSE and IQR.
* `rose_picking_manual_only.csv` — the picking metrics at threshold 0.30 on
  the analysts' picks alone (no RED-PAN-60s repicks), from
  `../benchmark/build_subset_tables.py`, with the false positives on the noise
  windows scaled by the analysts' share of the labels.

* `predictions/<model>.preds.csv.gz` — the picks of each model on the test
  traces, from which the tables above are counted: one row per model, test
  trace and labelled phase (`trace_name`, `source_id` and `phase` join it to
  the release metadata), and in `preds` every pick of that phase at a
  probability of 0.05 or more as `[offset from the label time (s),
  probability]`. `paper/table04_subsets.py` scores the subsets of the paper
  from them and first checks that they give the true positives of
  `rose_picking.csv`.

## STEAD pool (103 040 events + 23 526 noise)

* `stead_picking.csv`     — per model × threshold and phase: TP, FP, FN,
  precision, recall, F1 and residual statistics. FP counts the unmatched picks
  on the event traces and all picks on the STEAD noise traces.
* `stead_detection.csv`   — trace-level T1 + detection-box quality on STEAD.

## Threshold sweep

Each CSV has rows for every (model, threshold) combination over the
six-point sweep `{0.05, 0.10, 0.20, 0.30, 0.50, 0.70}`. The tables below are at
**threshold 0.30**; the bold rows are the three checkpoints in `../models/`,
the others are the SeisBench baselines.

## Leaderboard — RoSE pool, threshold 0.30

Phase picking (FP counted on the middle 60 s of the 13 316 noise windows of the
test split; a pick matches a label within 0.5 s for P and 1.0 s for S) +
trace-level event-vs-noise detection (only meaningful for models with a
detection head; a noise window with any pick is a false detection). The last
column is the share of the noise windows with a pick:

| Model | P prec | P rec | **P F1** | S prec | S rec | **S F1** | det F1 | det MCC | Noise windows with a pick |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **EQT-RoSE**        | 1.000 | 0.673 | 0.804 | 0.999 | 0.621 | 0.766 | **0.997** | **0.991** | 0.2% |
| **PhaseNet-RoSE**   | 0.996 | 0.716 | **0.833** | 0.997 | 0.708 | **0.828** | — | — | 1.1% |
| **RED-PAN-60s**     | 0.998 | 0.693 | 0.818 | 1.000 | 0.703 | 0.825 | 0.934 | 0.830 | 0.3% |
| EQT-instance        | 0.999 | 0.653 | 0.790 | 0.999 | 0.359 | 0.528 | 0.760 | 0.576 | 0.2% |
| PhaseNet-instance   | 0.996 | 0.658 | 0.793 | 0.998 | 0.363 | 0.533 | — | — | 0.7% |
| EQT-ethz            | 0.974 | 0.589 | 0.734 | 0.993 | 0.401 | 0.571 | 0.659 | 0.447 | 4.1% |
| PhaseNet-ethz       | 0.996 | 0.546 | 0.705 | 0.998 | 0.301 | 0.463 | — | — | 0.6% |
| EQT-stead           | 1.000 | 0.508 | 0.674 | 1.000 | 0.562 | 0.719 | 0.843 | 0.678 | 0.02% |
| PhaseNet-stead      | 1.000 | 0.368 | 0.538 | 0.998 | 0.684 | 0.812 | — | — | 0.2% |

The noise windows limit what precision shows:

* The windows are not a neutral sample of Romanian noise. A window was kept
  only if four pickers found no P or S peak above 0.1 in it: RED-PAN 60 s (the
  weights of RED-PAN-60s here), PhaseNet+, and the original EQTransformer and
  PhaseNet weights (`docs/SEISBENCH_FORMAT.md`, "Noise chunks"). Models that
  behave like these four, RED-PAN-60s above all, pick less on this set by
  construction, so its false-positive rates are optimistic, most of all for
  RED-PAN-60s.
* EQT-RoSE and PhaseNet-RoSE were trained with the noise windows of the
  training split, which were selected by the same rule. The test-split windows
  were not used in training, but they are the same kind of noise.
* "Noise" means no detected local arrival, so some windows may hold small real
  events.
* RED-PAN-60s was trained with the same development and test split as RoSE,
  so these test-split windows belong to events outside its training set.

RED-PAN-60s is partly scored against its own picks. The RoSE labels have two
sources (`trace_p_status`, `trace_s_status`): analysts' picks, and repicks made
with the checkpoint `REDPAN_60s_240107`, which is RED-PAN-60s itself. In the
test split 11 643 of the 29 899 P labels (38.9%) and 12 630 of the 31 614 S
labels (40.0%) are its repicks, so its high F1 and small P residuals partly
measure agreement with itself. EQT-RoSE and PhaseNet-RoSE were fine-tuned on
the same mixed labels.

Scored on the analysts' picks alone (18 256 P and 18 984 S labels; false
positives on the RoSE noise windows scaled by the analysts' share of the labels;
`rose_picking_manual_only.csv`, from the per-label pick files with
`../benchmark/build_subset_tables.py`), PhaseNet-RoSE has the best P and S F1.
Every model loses recall on these labels, but RED-PAN-60s loses most, 0.071 (P)
and 0.081 (S) of F1 against 0.039 to 0.059 (P) and 0.023 to 0.058 (S) for the
others, and its P MAE rises from 0.071 s to 0.098 s:

| Model | P prec | P rec | **P F1** | P MAE | S prec | S rec | **S F1** | S MAE |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| **EQT-RoSE**        | 1.000 | 0.611 | 0.758 | 0.101 | 0.999 | 0.552 | 0.711 | 0.188 |
| **PhaseNet-RoSE**   | 0.995 | 0.660 | **0.793** | 0.091 | 0.997 | 0.628 | **0.770** | 0.210 |
| **RED-PAN-60s**     | 0.998 | 0.597 | 0.747 | 0.098 | 1.000 | 0.592 | 0.744 | 0.234 |
| EQT-instance        | 0.999 | 0.594 | 0.745 | 0.110 | 0.999 | 0.338 | 0.505 | 0.169 |
| PhaseNet-instance   | 0.996 | 0.607 | 0.754 | 0.108 | 0.998 | 0.339 | 0.507 | 0.162 |
| EQT-ethz            | 0.971 | 0.529 | 0.685 | 0.106 | 0.992 | 0.370 | 0.539 | 0.190 |
| PhaseNet-ethz       | 0.996 | 0.489 | 0.656 | 0.086 | 0.997 | 0.276 | 0.433 | 0.153 |
| EQT-stead           | 1.000 | 0.449 | 0.620 | 0.087 | 1.000 | 0.495 | 0.662 | 0.196 |
| PhaseNet-stead      | 1.000 | 0.315 | 0.479 | 0.079 | 0.998 | 0.609 | 0.756 | 0.209 |

Onset-time residuals over matched (true-positive) picks — MAE, MAD (median absolute
deviation from the median), RMSE, IQR in seconds (`rose_residual_stats.csv`; baselines omitted here):

| Model | P n | P MAE | P MAD | P RMSE | P IQR | S n | S MAE | S MAD | S RMSE | S IQR |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| EQT-RoSE       | 20 118 | 0.090 | 0.049 | 0.129 | 0.098 | 19 631 | 0.139 | 0.074 | 0.226 | 0.157 |
| PhaseNet-RoSE  | 21 397 | 0.075 | 0.035 | 0.123 | 0.072 | 22 389 | 0.148 | 0.059 | 0.254 | 0.140 |
| RED-PAN-60s    | 20 722 | 0.071 | 0.029 | 0.122 | 0.069 | 22 216 | 0.142 | 0.043 | 0.257 | 0.148 |

The counts are the true positives of the leaderboard (S within 1.0 s).

## Leaderboard — STEAD pool, threshold 0.30

Phase picking (FP counted on the event and noise traces) and
trace-level event-vs-noise detection (T1):

| Model | **P F1** | **S F1** | T1 F1 | T1 MCC | T1 AUC |
|---|--:|--:|--:|--:|--:|
| **EQT-RoSE**        | 0.936 | 0.959 | 0.990 | 0.947 | 0.989 |
| **PhaseNet-RoSE**   | 0.872 | 0.963 | 0.990 | 0.946 | —¹ |
| **RED-PAN-60s**     | **0.973** | 0.979 | 0.997 | 0.983 | 0.998 |
| EQT-instance        | 0.840 | 0.922 | 0.994 | 0.970 | 0.967 |
| PhaseNet-instance   | 0.947 | 0.901 | 0.981 | 0.906 | —¹ |
| EQT-ethz            | 0.894 | 0.871 | 0.980 | 0.887 | 0.938 |
| PhaseNet-ethz       | 0.702 | 0.840 | 0.992 | 0.954 | —¹ |
| EQT-stead           | 0.810 | 0.893 | **0.998** | **0.988** | **0.999** |
| PhaseNet-stead      | 0.931 | **0.981** | 0.993 | 0.965 | —¹ |

T1 counts a trace as an event when it has any pick at the threshold. T1 AUC
ranks the traces by their peak detection probability instead, so it is not the
ROC of the T1 decision; for the EQTransformer models a trace without a
detection above 0.05 scores 0.

¹ PhaseNet has no detection head, so T1 is whether it gives any pick at the
threshold. There is no probability per trace, so there is no ROC-AUC.

**Summary:** on RoSE, **PhaseNet-RoSE** has the best P and S pick F1 (0.833
and 0.828), and also on the analysts' picks alone (0.793 and 0.770).
**EQT-RoSE** has the best event-detection F1 (0.997, MCC 0.991).
On STEAD, **RED-PAN-60s** has the best P F1 (0.973) and PhaseNet-stead the
best S F1 (0.981; RED-PAN-60s 0.979), and the STEAD-fine-tuned EQT-stead leads
T1 (0.998), with EQT-RoSE at 0.990.

## RED-PAN-60s on records longer than 60 s

RED-PAN-60s reads 60-s windows. For a longer record, `rose.redpan_inference`
pads both ends with spectrum-matched noise and averages sliding windows over
it. Each pad is matched to its own end of the record, and the noise generator
is seeded on every call, so a run gives the same probabilities each time. The
RoSE noise windows do not use this padding: a 60-s window goes to the model
directly.

## Regenerating

`bash phase_picking/benchmark/regenerate_results.sh` rebuilds the seven
leaderboard CSVs (see `../benchmark/README.md`). It runs `phase_picking/benchmark/run_inference.py` (stage a —
per-model inference → `eval/`, with the RoSE test noise windows exported by
`export_rose_noise.py` and their false picks counted by `bench_noise_fp.py`)
then `phase_picking/benchmark/build_leaderboard.py --update-results` (stage b —
aggregates → these CSVs). `build_leaderboard.py` internally drives
`build_rose_final_benchmark.py` / `build_rose_residual_stats.py` /
`build_subset_tables.py` / `build_stead_full_benchmark.py`, each of which also
prints its threshold-0.30 leaderboard table to stdout
(`python phase_picking/benchmark/build_leaderboard.py --threshold 0.5` displays
another threshold, and the CSVs always have the full sweep). It needs the RoSE
and STEAD test datasets. To rebuild *without* overwriting these files, run the
two stages directly and drop `--update-results` from the second. It then
writes only under `eval_dir` of `benchmark/config.json` (default `eval/`,
gitignored).
