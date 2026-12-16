# Test datasets

The benchmark runs on two test sets — **RoSE** (Romanian local earthquakes) and
the **STEAD test split** (Mousavi et al., 2019). The raw waveforms are external
and multi-GB, so this directory ships only the **index files** that pin down
exactly which traces make up each test set. Point the benchmark scripts at the
waveforms with `--rose-dir` / `--stead-dir` (or set `ROSE_DATA_DIR` / `STEAD_DIR`).

**Quick start**:

```bash
# 1. download both datasets (see RoSE waveforms / STEAD waveforms below)
export ROSE_DATA_DIR=/path/to/rose
export STEAD_DIR=/path/to/STEAD/benchmark_stead
# 2. run the benchmark (writes phase_picking/results/*.csv)
bash ../regenerate_results.sh                # or: --num-test 200 for a quick subset
```

## Index files in this directory

| File | Rows | Columns | Description |
|---|---:|---|---|
| `rose_test_index.csv`   | 32 821  | `trace_name, source_id, split, year, trace_chunk` | RoSE traces of the **test** split of data version 6 (versions 7 and 8 have the same test traces), taken from the `split` column of the released metadata (all chunks). For every trace this split equals `rose.splits.hash_split` with salt `ROMPLUS-singleEQ-v1`. All rows have `split == test`. `trace_name` is the SeisBench bucket key into `waveforms{trace_chunk}.hdf5`. Bucket names repeat across the chunks `{YEAR}` and `{YEAR}b`, so read `trace_name` together with `trace_chunk`. |
| `stead_test_index.csv`  | 103 040 | `trace_name, p_sample, s_sample, p_sample_original, s_sample_original, ps_residual_sec, ps_group` | STEAD **event** test traces with P/S sample positions (in the 27 000-sample, 100 Hz, ENZ window used by `phase_picking/benchmark/bench_stead_test.py`). |
| `stead_noise_index.csv` | 23 526  | `trace_name` | STEAD **noise** test traces — the real-negative pool for trace-level event-vs-noise (T1) metrics. |

These files are versioned with the code so the benchmark composition is fixed
and reproducible; only the waveform arrays themselves need to be fetched.

## RoSE waveforms

* **Format**: SeisBench `WaveformDataset` — `waveforms{CHUNK}.hdf5` +
  `metadata{CHUNK}.csv` for the chunks `{YEAR}` and `{YEAR}b`, and a `chunks`
  list (channels Z, N, E at 100 Hz). The
  test-split earthquake traces are 90–178 s long (median 128 s; one trace of
  45 s), with the P arrival about 30 s after the start, so RED-PAN-60s runs on
  them in sliding windows. The 100-s noise windows are in the
  `noise{YEAR}` chunks; `../export_rose_noise.py` writes the test-split ones in
  the STEAD noise layout below.
* **Source**: the RoSE data record on Zenodo
  ([`10.5281/zenodo.23153183`](https://doi.org/10.5281/zenodo.23153183)).
* **Split column**: the released `metadata{CHUNK}.csv` have the `split`
  column (`train`, `dev`, `test`; `val` in place of `dev` before data version
  8). `rose.dataset.RoSE.dev()` and `train_dev_test()` read both. Nothing needs
  to be built.
* Then `export ROSE_DATA_DIR=/path/to/rose` and pass `--rose-dir "$ROSE_DATA_DIR"`.

## STEAD waveforms

* **Format**: a flat directory with the two index CSVs above and per-trace
  `.npy` arrays:

  ```
  <stead-dir>/metadata.csv                       # == stead_test_index.csv
  <stead-dir>/metadata_noise.csv                 # == stead_noise_index.csv
  <stead-dir>/waveforms/<trace_name>.npy         # (27000, 3) ENZ float32 per event
  <stead-dir>/noise_waveforms/<trace_name>.npy   # (27000, 3) ENZ float32 per noise
  ```

  (The two CSVs in `<stead-dir>/` are byte-identical to the ones shipped here —
  copy them in, or symlink.) Each event array is the 60-s STEAD trace shifted
  so that its P arrival is at sample 9000 (90 s; `p_sample_original` is the P
  sample in the STEAD trace), with generated noise (RED-PAN's spectrum-matched
  noise padding) filling the samples before and after it; each noise array
  holds the 60 s of the STEAD noise trace followed by 210 s of zeros.
* **Source**: STEAD original release — <https://github.com/smousavi05/STEAD>
  (100 Hz, channel order E, N, Z). The script that wrote the `.npy` arrays from
  the STEAD HDF5 is not in this repository.
* Then `export STEAD_DIR=/path/to/stead/benchmark_stead` and pass
  `--stead-dir "$STEAD_DIR"`.

## Sizes

| Dataset | Traces | Waveform disk | Index file (here) |
|---|---:|---:|---|
| RoSE test    |  32 821 | 38.0 GB (all earthquake chunks; the test traces are in every chunk) | `rose_test_index.csv` (1.7 MB) |
| STEAD events | 103 040 | ~30 GB | `stead_test_index.csv` (5.4 MB) |
| STEAD noise  |  23 526 |  ~6 GB | `stead_noise_index.csv` (0.6 MB) |
| **Total**    | **159 387** | **~74 GB** | |

If disk is tight, run a subset with `--num-test N` (caps each pool at `N`
traces — for the RoSE pool it draws a random sample; for the STEAD pools it
takes the *first* `N` traces, so a small slice can be unrepresentative). A
few-thousand-trace subset is enough to spot-check that the checkpoints load
and pick sanely; for the published numbers use the full pools (the committed
`../../phase_picking/results/*.csv`).
