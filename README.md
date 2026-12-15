# RoSE — Romanian SEismic Dataset

[![tests](https://github.com/tso1257771/RoSE/actions/workflows/tests.yml/badge.svg)](https://github.com/tso1257771/RoSE/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/tso1257771/RoSE/blob/main/pyproject.toml)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20250669.svg)](https://doi.org/10.5281/zenodo.20250669)

> A Romanian seismic waveform toolkit with enhanced phase labels, three
> trained phase pickers, and a fixed benchmark.

This repository contains software for the **RoSE Romanian seismic dataset**
(2014–2024) in [SeisBench](https://github.com/seisbench/seisbench) format.
Data version 8 has 19,230 events, 222,433 earthquake traces with 416,720 phase
labels, a pick table of 429,913 picks, and 89,670 noise windows of 100 s from
the same stations ([`docs/DATASET.md`](docs/DATASET.md)). The bulletin origins
of all events come from the NIEP analyst bulletin, and the magnitudes from the
ROMPLUS catalog and the NIEP bulletin. The hypocenters are relocated with ADLoc
and hypoDD ([`relocation/`](relocation/README.md)). The analyst picks, waveform
windows, and response files were supplied separately for this study. They are
not part of ROMPLUS. The data files are restricted until the RoSE data paper is
accepted. The authors plan to release them under CC BY 4.0 at that time.

The repository also has the train, dev and test split, training scripts that
fine-tune `seisbench.models.EQTransformer` and `PhaseNet` on RoSE, three
published phase picker checkpoints (`phase_picking/models/`) with loaders
(`rose.load_eqt_rose`, `load_phasenet_rose`, `load_redpan_tf60`), the benchmark
tables (`phase_picking/results/`) and the code that produces them
(`phase_picking/benchmark/`), the magnitude scales (`magnitudes/`), and the
relocation steps that build the release tables (`relocation/`).

---

## I want to…

| Goal                                              | Read / run |
|---|---|
| **Load and browse the dataset**                   | [Quickstart](#quickstart) below + `examples/01_load_and_browse.py` |
| See what the dataset contains and where it comes from | [`docs/DATASET.md`](docs/DATASET.md) |
| Look up a file or column, or a known issue         | [`docs/SEISBENCH_FORMAT.md`](docs/SEISBENCH_FORMAT.md) |
| **Use a published picker on my data**             | [Use the published pickers](#use-the-published-pickers) below + `examples/04_picker_inference.py` + [`phase_picking/models/README.md`](phase_picking/models/README.md) |
| Reproduce the benchmark tables (`phase_picking/results/*.csv`)   | `bash phase_picking/benchmark/regenerate_results.sh` — see [`phase_picking/benchmark/README.md`](phase_picking/benchmark/README.md) (needs the RoSE + STEAD test data) |
| **Fine-tune EQT / PhaseNet on RoSE**              | [Training & benchmarking](#training--benchmarking) below + `phase_picking/training/` |
| Run a single picker on RoSE / STEAD                | `phase_picking/benchmark/bench_pickers_rose.py`, `bench_stead_test.py` |
| Build the SeisBench bundle from the native HDF5    | [`docs/DATASET.md`](docs/DATASET.md#native-hdf5-schema) + `rose.convert.convert_all` |
| **Pick which magnitude to use**                    | [`docs/MAGNITUDES.md`](docs/MAGNITUDES.md) |
| Apply the released magnitude scale to another earthquake | `rose.magnitudes` — see [`magnitudes/README.md`](magnitudes/README.md) |
| Reproduce the magnitude calibration tables         | `ROMANIA_ROOT=… bash magnitudes/regenerate_magnitudes.sh` (needs the driver inputs, which are not published; see [`magnitudes/README.md`](magnitudes/README.md#rerunning-the-drivers)) |
| Reproduce the relocated catalogue (ADLoc, station terms, hypoDD) | `bash relocation/run_all.sh` — see [`relocation/README.md`](relocation/README.md) (needs the data record and QuakeConsensus) |
| Remake the figures, Table 3 and the text numbers of the dataset paper | `bash paper/run_all.sh` — see [`paper/README.md`](paper/README.md) (needs the data record) |
| Deposit or update the Zenodo records                | [`docs/ZENODO.md`](docs/ZENODO.md) |
| Load RoSE weights via `seisbench.models.X.from_pretrained("rose")` | [`seisbench_compat/README.md`](seisbench_compat/README.md) — converter + smoke test |

---

## Install

The package lives in `pyproject.toml` (Python ≥ 3.10). Pick the path that fits
your tooling:

```bash
git clone https://github.com/tso1257771/RoSE.git
cd RoSE

# A) uv (fastest, recommended)
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[cpu]"        # or .[cuda] for GPU work

# B) pip, Python 3.11 (the pinned versions of requirements.txt)
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# C) Docker (CPU-only image; mount data/ as a volume — see "Docker" below)
docker build -t rose:cpu .
```

Optional extras: `.[bench]` adds `scikit-learn` for the benchmark scripts,
`.[tf]` adds `tensorflow` for the RED-PAN-60s picker, and `.[dev]` adds
`pytest` and `ruff`.

The waveform files, StationXML files, and compiled catalog and pick tables are
not part of this repository. They are in the RoSE data record
([`10.5281/zenodo.23153183`](https://doi.org/10.5281/zenodo.23153183)). The
code can read local copies that the user is authorized to use. See
[`docs/SEISBENCH_FORMAT.md`](docs/SEISBENCH_FORMAT.md) for the file formats.

---

## Quickstart

```python
from rose import RoSE

data = RoSE("/path/to/data/rose", component_order="ZNE")  # PhaseNet/EQT order
print(len(data), "traces")

wf_counts, meta = data.get_sample(0)            # raw counts, shape (3, npts)
wf_phys,   meta = data.get_sample_physical(0)   # M/S or M/S**2; divides by per-trace
                                                # sensitivity, raises on missing response
```

`RoSE(path)` returns the earthquake traces. To load the noise windows as well,
pass `include_noise=True` and select a class on `trace_category`. For the noise
alone pass `chunks=[f"noise{y}" for y in range(2014, 2025)]`.

The waveforms are stored in **counts**, ZNE, at 100 Hz. The columns
`trace_sensitivity_{e,n,z}` convert them to physical units. Some traces have no
sensitivity
([`docs/SEISBENCH_FORMAT.md`](docs/SEISBENCH_FORMAT.md#station-files-and-responses)).

---

## Tutorials (`examples/`)

Four runnable examples, each end-to-end against the published dataset:

1. **`01_load_and_browse.py`** — open the bundle, filter on
   `trace_p_snr_db` / `source_magnitude`, plot a random pick.
2. **`02_eqt_instance_vrancea.py`** — full demo on the *M*<sub>w</sub> 5.55
   Vrancea slab event (2018-10-28, 153 km depth, 68 stations): rebuild an
   ObsPy `Stream` from SeisBench, run `EQTransformer.from_pretrained("instance")`
   for comparison with a picker not trained on RoSE, plot a record section with catalog
   and model picks plus residuals.
3. **`03_event_ground_motion.py`** — single-event ground-motion workflow:
   waveform QC (`rose.qc`), Arias-intensity D5–95 coda window, instrument
   response removal from the bundled StationXML, PGA / PGV / PGD per pick
   source. Requires `data/rose_stationxml/`.
4. **`04_picker_inference.py`** — runs the three published checkpoints
   (PhaseNet-RoSE, EQT-RoSE, RED-PAN-60s) on a few test traces. Input is in
   **Z, N, E** order. Each model normalises its own input (`norm="peak"` for
   the SeisBench checkpoints, Z-score per window for RED-PAN), so the script
   only demeans, detrends and band-passes the stream (1–45 Hz Butterworth by
   default; `--highpass` and `--lowpass` override, `0` disables either). It
   saves one PNG per trace, `outputs/04_picker_inference/trace_<idx>.png`,
   with the Z, N, E waveforms above the probability curves of the three
   models on one time axis, and prints a residual table per model.
   RED-PAN-60s needs `.[tf]` (TensorFlow). `--no-redpan` skips it.

```bash
python examples/01_load_and_browse.py     # outputs/01_load_and_browse.png
python examples/04_picker_inference.py    # outputs/04_picker_inference/trace_*.png
```

---

## Use the published pickers

Three trained checkpoints ship under [`phase_picking/models/`](phase_picking/models/) — EQT-RoSE (1.6 MB),
PhaseNet-RoSE (1.1 MB) and RED-PAN-60s (5.8 MB). Each has a loader in the
`rose` package that returns an object with the SeisBench interface:

```python
from rose import load_eqt_rose          # also load_phasenet_rose, load_redpan_tf60

model = load_eqt_rose()                  # loads phase_picking/models/eqt_rose/eqt_rose.pt (weights_only=True)
out   = model.classify(stream,           # an ObsPy Stream in ZNE order
                       P_threshold=0.3, S_threshold=0.3, detection_threshold=0.3)
print(out.picks, out.detections)
```

`load_redpan_tf60()` needs TensorFlow (the `.[tf]` extra) and reorders ZNE to
ENZ internally. To avoid TensorFlow, port the bundled checkpoint to PyTorch with
`scripts/convert_redpan_60s.py` from
[RED-PAN-Motion](https://github.com/tso1257771/RED-PAN-Motion), which
reproduces it to 1.2e-7 (largest absolute difference, picker and detector).
`examples/04_picker_inference.py` runs all three on test traces.
[`phase_picking/models/README.md`](phase_picking/models/README.md) has the model
cards (architecture, training recipe, dev loss) and `SHA256SUMS` to verify the
checkpoints.

To load the SeisBench checkpoints with the upstream `from_pretrained` API
instead of the `rose.load_*` helpers,
[`seisbench_compat/`](seisbench_compat/README.md) converts the same `.pt` files
into the SeisBench weight format (`<model>/rose.pt.v1` + `<model>/rose.json.v1`),
which gives weights identical to those of the helpers. The same README
describes how to submit the weights to SeisBench.

---

## Benchmark headlines

Threshold 0.30, on the test split of RoSE data version 6 (versions 7 and 8 keep its traces, labels and
split) and on the STEAD test set.
[`results/README.md`](phase_picking/results/README.md) has the full tables
for all 9 models (the 3 bundled checkpoints and the EQT and PhaseNet
baselines), all 6 thresholds and the onset residuals, and the CSVs are
`phase_picking/results/*.csv`.

| Pool  | Best phase-pick F1 (P / S)        | Best event-detection F1                  |
|---|---|---|
| **RoSE**  | **PhaseNet-RoSE** 0.833 (P); **PhaseNet-RoSE** 0.828 (S) | **EQT-RoSE** 0.997 (MCC 0.991)  |
| **STEAD** | **RED-PAN-60s** 0.973 (P); **PhaseNet-stead** 0.981 (S) | **EQT-stead** 0.998; **EQT-RoSE** 0.990  |

`bash phase_picking/benchmark/regenerate_results.sh` produces these tables
([`phase_picking/benchmark/README.md`](phase_picking/benchmark/README.md)).
Each pool is scored with its own noise: the RoSE false positives are counted on
the 13,316 noise windows of the RoSE test split. On STEAD they are the unmatched
picks on the event traces and all picks on the STEAD noise traces. `results/README.md` also scores the analysts' picks alone (39% of the
P and 40% of the S test labels are RED-PAN-60s repicks, and on the analysts'
picks PhaseNet-RoSE leads both phases), and describes how RED-PAN-60s pads
records longer than 60 s.

---

## Training & benchmarking

The training and benchmark code is in `phase_picking/`. Paths come from the
environment variables `ROSE_DATA_DIR` and `STEAD_DIR` (see `.env.example`) or
from the `--rose-dir` and `--stead-dir` flags.

```bash
uv pip install -e ".[cuda,bench]"       # or ".[cpu,bench]", and .[tf] adds TF for RED-PAN-60s

# Fine-tune EQT / PhaseNet on RoSE (DDP, AMP, Adam, INSTANCE-init); the released
# metadata carry the split column, and --include-noise adds the noise windows
python phase_picking/training/train_eqt_rose.py --epochs 100 --batch-size 64 --lr 1e-4 \
    --sigma 10 --seed 42 --bandpass-low 1.0 --bandpass-high 45.0 --detection-factor 0.7 \
    --init-weights instance --norm peak --include-noise
python phase_picking/training/train_phasenet_rose.py --epochs 100 --batch-size 256 --lr 1e-4 \
    --sigma 10 --seed 42 --init-weights instance --norm peak --include-noise

# Reproduce the benchmark CSVs (all 9 pickers × RoSE/STEAD test sets)
bash phase_picking/benchmark/regenerate_results.sh                # full run
bash phase_picking/benchmark/regenerate_results.sh --num-test 200 # quick subset
```

Splits use `rose.splits.hash_split` (salt `ROMPLUS-singleEQ-v1`), so every
trace of one event stays in the same split. 45 pairs of events are one
earthquake entered twice in the bulletin, and 23 of these pairs are in
different splits (71 test traces). They are listed in
[`docs/SEISBENCH_FORMAT.md`](docs/SEISBENCH_FORMAT.md#earthquakes-entered-twice).
PyTorch checkpoints are loaded via `rose.checkpoint_io.safe_torch_load`
(`weights_only=True`). The RED-PAN `.hdf5` is a Keras model — verify against
`phase_picking/models/SHA256SUMS` before loading from untrusted sources.

Full details: [`phase_picking/benchmark/README.md`](phase_picking/benchmark/README.md)
and [`phase_picking/models/README.md`](phase_picking/models/README.md).

---

## Docker

A reproducible CPU image is provided. The tutorials read the dataset path from
`ROSE_DATA_DIR` (default `/data` inside the image). Mount a local copy that you
are authorized to use and run any tutorial directly:

```bash
docker build -t rose:cpu .
docker run --rm -it -v $(pwd)/data/rose:/data:ro \
    rose:cpu python 01_load_and_browse.py
```

Example 03 also reads the station files (`rose_stationxml.zip` unpacked). The
`Dockerfile` header gives its run line.

The local `data/` directory is excluded from the image (`.dockerignore`). Mount
it as a volume.

---

## Tests

The unit suite exercises the `rose` package directly (no large dataset needed):

```bash
pip install -e ".[dev]"
pytest tests/ -q
```

`tests/test_splits.py` pins the deterministic split partition bit-for-bit.
GitHub Actions runs the same suite on Python 3.10 / 3.11 / 3.12 for every
push and PR (the badge at the top reflects current status).

---

## Repo layout

```
RoSE/                              # ── the RoSE software toolkit
├── rose/                          # the importable package: RoSE loader · convert · qc · splits
│   │                              #   + the picker loaders (pickers.load_*, checkpoint_io, redpan_inference/)
│   └── magnitudes/                #   the released Mw and ML scales (+ the two vendored measurement packages)
├── docs/                          # DATASET.md (content), SEISBENCH_FORMAT.md (files, columns), MAGNITUDES.md, ZENODO.md
├── examples/                      # 01, 02, 03, 04 — runnable tutorials
├── tests/                         # pytest unit tests
├── stationxml_sources/sc3ml_niep/ # SeisComP SC3ML → FDSN StationXML helper
├── magnitudes/                    # ── the magnitude calibration: the tables, the drivers that made them
│   ├── calibration/               #   every coefficient of both scales, with its standard error
│   ├── ml/                        #   local magnitude drivers + README (the method)
│   └── mw/                        #   moment magnitude drivers + README (the method)
├── relocation/                    # ── the relocation of the catalogue (ADLoc, station terms, hypoDD) and the release tables
├── paper/                         # ── the figures, Table 3 and the text numbers of the dataset paper
├── phase_picking/                 # ── the phase-picking extension (built on the `rose` API + SeisBench)
│   ├── README.md
│   ├── models/                    #   the 3 published checkpoints + SHA256SUMS + model cards
│   ├── results/                   #   the pre-computed benchmark CSVs (the published numbers)
│   ├── training/                  #   SeisBench EQT / PhaseNet RoSE fine-tuning + cloud/ launchers
│   └── benchmark/                 #   the pipeline: run_inference.py (a) + build_leaderboard.py (b)
│                                  #     + config.json + the bench_*/build_* stage scripts + data/ (test indices)
└── seisbench_compat/              # ── bridge to seisbench.models.X.from_pretrained("rose")
    │                              #   convert.py + smoke_test.py + README.md
    └── weights/                   #   regenerated artifacts (gitignored): <model>/rose.{pt,json}.v1
```

(Everything under `data/` is gitignored. `outputs/`, `checkpoints/`,
`phase_picking/benchmark/eval/`,
`rose_split_index.*`, `seisbench_compat/weights/` are gitignored — see
`.env.example` / `phase_picking/benchmark/config.json`.)

---

## Data sources and known issues

[`docs/DATASET.md`](docs/DATASET.md#sources) gives the source of each part of
the dataset: event parameters, hypocenters, magnitudes, analyst picks,
RED-PAN-60s repicks, waveforms and station files.
[`docs/SEISBENCH_FORMAT.md`](docs/SEISBENCH_FORMAT.md#known-issues-in-the-earthquake-traces)
lists the known issues, among them 19,230 traces without a P label, 45
earthquakes entered twice in the bulletin, late RED-PAN S labels at seven
streams, and traces recorded at 200 Hz that were decimated without a low-pass
filter.

---

## Citation

**Toolkit (this repository) — v0.7.0.** Cite the concept DOI
[`10.5281/zenodo.20250669`](https://doi.org/10.5281/zenodo.20250669), which always
resolves to the newest version, and name the version you used. The v0.7.0 record
is [`10.5281/zenodo.25172430`](https://doi.org/10.5281/zenodo.25172430), the v0.6.0 record
is [`10.5281/zenodo.24810666`](https://doi.org/10.5281/zenodo.24810666), the v0.5.0 record
is [`10.5281/zenodo.24753373`](https://doi.org/10.5281/zenodo.24753373), the v0.4.4 record
is [`10.5281/zenodo.24269651`](https://doi.org/10.5281/zenodo.24269651), the v0.4.3 record
is [`10.5281/zenodo.23840686`](https://doi.org/10.5281/zenodo.23840686), the v0.4.2 record
is [`10.5281/zenodo.23790328`](https://doi.org/10.5281/zenodo.23790328), the v0.4.1 record
is [`10.5281/zenodo.23786822`](https://doi.org/10.5281/zenodo.23786822), the v0.4.0 record
is [`10.5281/zenodo.23717128`](https://doi.org/10.5281/zenodo.23717128), the v0.3.0 record
is [`10.5281/zenodo.23157260`](https://doi.org/10.5281/zenodo.23157260), and the v0.1.0
record is [`10.5281/zenodo.20250670`](https://doi.org/10.5281/zenodo.20250670).

```bibtex
@software{liao_rose_2026,
  author    = {Liao, Wu-Yu and Manea, Elena-Florinela and M{\u a}rmureanu, Alexandru and Lee, En-Jui},
  title     = {{RoSE — Romanian SEismic Dataset Toolkit}},
  year      = 2026,
  version   = {v0.7.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20250669},
  url       = {https://doi.org/10.5281/zenodo.20250669}
}
```

GitHub's "Cite this repository" sidebar renders the same info from
[`CITATION.cff`](CITATION.cff).

**Dataset.** The RoSE dataset record (concept DOI
[`10.5281/zenodo.23153183`](https://doi.org/10.5281/zenodo.23153183), which
resolves to the newest version; the versions are listed in
[`docs/ZENODO.md`](docs/ZENODO.md#data-record-versions)) has its files
restricted until the RoSE data paper is accepted. The ROMPLUS 984–2022 citation applies to
the event catalog fields from that release. It does not apply to phase picks,
waveforms, response metadata, or later NIEP products. Please also cite the
networks that recorded the earthquake waveforms: RO ([`10.7914/SN/RO`](https://doi.org/10.7914/SN/RO)), GE ([`10.14470/TR560404`](https://doi.org/10.14470/TR560404)), BS ([`10.7914/SN/BS`](https://doi.org/10.7914/SN/BS)), MD ([`10.7914/SN/MD`](https://doi.org/10.7914/SN/MD)), SJ ([`10.7914/SN/SJ`](https://doi.org/10.7914/SN/SJ)), HU ([`10.14470/UH028726`](https://doi.org/10.14470/UH028726)), MN ([`10.13127/SD/fBBBtDtd6q`](https://doi.org/10.13127/SD/fBBBtDtd6q)), KO ([`10.7914/SN/KO`](https://doi.org/10.7914/SN/KO)), TU ([`10.7914/SN/TU`](https://doi.org/10.7914/SN/TU)) and CZ ([`10.7914/SN/CZ`](https://doi.org/10.7914/SN/CZ)).

**Model architectures** the bundled pickers extend: RED-PAN —
Liao et al. 2022; SeisBench — Woollam et al. 2022; PhaseNet —
Zhu & Beroza 2019; EQTransformer — Mousavi et al. 2020. Per-model
cards: [`phase_picking/models/README.md`](phase_picking/models/README.md).

**Software** — the RED-PAN 60 s model bundled here as
`redpan_tf60/train.hdf5` is the published `REDPAN_60s_240107` checkpoint.
[RED-PAN-Motion](https://github.com/tso1257771/RED-PAN-Motion) (MIT) has a
PyTorch implementation of the same architecture and the converter named in
[Use the published pickers](#use-the-published-pickers). The amplitude window
of the measured magnitudes comes from the same package.

---

## License

This repository is a software toolkit. Everything in it — the `rose`
package, the `phase_picking/{benchmark,training}/` scripts, the three
bundled model weights (`*.pt` / `*.hdf5`), the examples, tests, docs,
configs, and `SHA256SUMS` — is released under the **MIT License**
([`LICENSE`](LICENSE)).

The RoSE dataset is not included in this repository. The authors plan to
release its files under CC BY 4.0 when the RoSE data paper is accepted.
The archived v0.1.0 and v0.3.0 code records are also restricted because their
original source packages contained the event catalog. ROMPLUS supplies the
ROMPLUS magnitudes of the event table. It is not the source or license for the
phase picks, waveforms, or StationXML files.
