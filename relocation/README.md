# Relocation of the RoSE catalogue: ADLoc, station terms and hypoDD

This folder makes the relocated catalogue of RoSE from the data record and the release tables built from it.
Every event is located with ADLoc and station terms on a 1-D velocity model, which gives a solution for 19,158
of the 19,230 events. The located events are then
relocated with hypoDD. The steps use [QuakeConsensus](https://github.com/tso1257771/QuakeConsensus)
(`quakeconsensus.pipeline`) unchanged, as a library. QuakeConsensus is not public yet, so the steps cannot be
rerun elsewhere until it is.

## Outputs

`run_all.sh` writes everything into one folder, `ROSE_RELOCATION_OUT` (default `outputs/relocation/`):

| File | Content |
|---|---|
| `catalog.csv` | The relocated catalogue, with the columns of the data version 6 event table `Enhanced_ROMPLUS_catalog.csv` and `raw_depth_fixed` after `raw_depth` (see `09_product.py`) |
| `picks.csv` | The release pick table with the columns that depend on the hypocentre recomputed (`theo_arrival`, `TRes`, `back_azimuth`, `epi_dist`, `hyp_dist`) and `station_term` (s) after `TRes` |
| `catalog_details.csv` | Per event: depth class, start and rule columns, the source of the final hypocentre, hypoDD's errors and rms, ADLoc's rms and inlier count |
| `adloc_catalog.csv` | ADLoc with station terms: `event_id`, `time_iso`, `time` (epoch s), `latitude`, `longitude`, `depth` (km), `rms`, `n_inliers`, `n_used`, `inlier_ratio`, `adloc_score`, `adloc_residual_time`, `azimuthal_gap`, `n_p_inliers`, `n_s_inliers` |
| `adloc_picks.csv` | Every pick used, with its ADLoc residual (s) and inlier flag without (`_before`) and with (`_after`) station terms |
| `station_terms.csv` | `station`, `p`, `s` (s), `n_p`, `n_s` (inlier picks behind each term). ADLoc subtracts the term from the observed arrival, so a positive term is a site whose arrivals come late for the model |
| `hypodd_events.csv` | hypoDD: `event_id`, `time`, `latitude`, `longitude`, `depth`, `rms`, `n_inliers`, `start`, `erh`, `erz` (km), `relocated` |
| `summary.md` | The numbers of the run (`summary.py`) |
| `work/` | Inputs of each step, the velocity grid, the hypoDD model and runs, and one JSON file per step with its settings, counts, checks and package versions |

`catalog.csv` and `picks.csv` have the layout of the data version 6 release tables. Steps 20 to 26
lead from those tables to the files of data version 8. Data version 9 has the same tables, with one earthquake
chunk per year in place of `{YEAR}` and `{YEAR}b`.

## Method

| Step | Script | What it does |
|---|---|---|
| 1 | `01_prepare.py` | Sites: the station codes with picks inside the grid, at their release positions (203, listed in `sites.txt`). Picks: `final_arrival` at those sites, one per event, site and phase. Seeds: the bulletin origin (`raw_*`) and depth class of every event |
| 2 | `02_velocity.py` | Vp and Vs of Table 2 of Koulakov et al. (2010) (`koulakov2010_table2.csv`) on a 3 km grid over 20–30.5° E, 42.5–48.7° N, −3 to 198 km |
| 3 | `03_tables.py` | P and S travel-time tables of the 203 sites with PyKonal (`eik_pykonal.py`), written where QuakeConsensus's `ADLoc3D` looks for them |
| 4 | `04_adloc.py` | ADLoc with QuakeConsensus's settings, from the bulletin epicentre and origin time at 5 km depth: once without terms, then 10 rounds of station-term fitting, then once with the fitted terms |
| 5 | `05_build_hypodd.sh` | hypoDD 2.1b and ph2dt, built with QuakeConsensus's `scripts/build_hypodd.sh` |
| 6 | `06_hypodd_model.py` | The same 1-D model as a hypoDD model file |
| 7 | `07_starts.py` | One rule for every event: start from the ADLoc location when ADLoc located the event, its depth is within 10 km of the bulletin depth, and it is deeper than 1.1 km; otherwise start from the bulletin origin |
| 8 | `08_hypodd.py` | `quakeconsensus.pipeline.hypodd.relocate` with its settings, from those starts |
| 9 | `09_product.py` | The final hypocentre: hypoDD's location where hypoDD relocated the event, otherwise its start. A crustal hypoDD result that moves 10 km or more from the bulletin depth, or lies at 1.1 km or shallower, takes the bulletin origin. Then `Nsta`, `Npha`, `gap`, `TRes_MAE`, `TRes_MAD` and the pick columns are recomputed |
| 10 | `summary.py` | `summary.md` |
| 11 | `11_release.py` | The release folder with the product's hypocentres (only when asked for; see below) |
| 18 | `18_release_fixes.py` | Not in `run_all.sh`: corrections of the folder of step 11, written as a new folder: labels only from a pick of the trace's own station code, no traces with another station's record, one position per station, the station files and the sensitivities that follow them. Needs the SAC archive (`--sac-dir`) and the station folder of the build (`--stationxml-dir`), which are not public |
| 19 | `19_release_final.py` | Not in `run_all.sh`: the last corrections, from the folder of step 18: the operators' station files at the stations of `release_final_operator_files.csv`, and the noise windows of `release_final_noise_removed.csv` left out. Needs the operators' station files (`--operator-dir`) |
| 20 | `20_hypodd_time_errors.sh` | Not in `run_all.sh`: hypoDD's origin time errors. hypoDD computes them but writes only the location errors to `hypoDD.reloc`; `hypodd_time_error.patch` adds one output file, `hypodd.reloc.et` (event id, origin time error in ms), and changes nothing else. The step builds hypoDD again with the QuakeConsensus patch and this patch, reruns every step 8 run in a copy of its folder (`work/hypodd_et/runs/`), and stops unless `hypodd.reloc`, `.loc`, `.res`, `.src` and `.sta` are byte-identical to those of step 8 |
| 21 | `21_location_errors.py` | Not in `run_all.sh`: location and origin time errors of the released hypocentres as one standard error, `work/location_errors.csv`. hypoDD rows: hypoDD's errors divided by 2.7955 (hypoDD writes them at the 95 % level; `erh` = mean of EX and EY, `erz` = EZ, and the origin time error of step 20). ADLoc rows: ADLoc gives none, so the errors of the linearized problem at ADLoc's final solution, from the picks it used, the station terms and the same tables (the step stops unless it reproduces ADLoc's residuals within 0.001 s); no depth error at the 198 km depth limit. With `--catalog IN --out OUT` it appends `ERH_hypoDD`, `ERZ_hypoDD`, `ERT_hypoDD`, `ERH_ADLoc`, `ERZ_ADLoc`, `ERT_ADLoc` (km, km, s) to a copy of a release event table: the columns of data version 7. Its two functions also take a list of events (step 22) |
| 22 | `22_all_solutions.py` | Not in `run_all.sh`: every solution of each event with its own errors, in a copy of the version 7 event table (40 columns). hypoDD: every relocated event, including the crustal results that step 9 replaced by the bulletin origin; ADLoc: every located event, with the errors of step 21 (no depth error where the depth is at 0 or 198 km). Bulletin: the origin time error, the semi-axes and azimuth of the error ellipse, the depth error and the rms that the NIEP bulletin gives for the origin in `raw_*`, as text (`--bulletin-errors`, a local file read from the bulletin) |
| 23 | `23_native_rates.py` | Not in `run_all.sh`: the sampling rate of every trace and noise window before the build resampled it to 100 Hz, from the header of its raw miniSEED record (the channel response periods only where no raw record is found; none was missing in data version 8). Lists the streams whose raw rate differs from `rose_channel_epochs.csv` |
| 24 | `24_label_snr.py` | Not in `run_all.sh`: the SNR of every label from the released trace with `rose.qc.label_snr_db` (mean removed, 1 Hz high-pass, RMS of the 5 s from the label over the 5 s before, largest of the components without a run of 100 equal samples, in dB; no value for a label less than 10 s after the trace start or less than 5 s before its end). Reads the HDF5 files only |
| 25 | `25_release_tables.py` | Not in `run_all.sh`: the 37 tables of data version 8 from those of version 7, step 22, step 23 and step 24, with the headers of `rose/schema.py` ([`docs/SEISBENCH_FORMAT.md`](../docs/ZENODO.md#reading-earlier-versions) lists every change). Every other cell keeps its text. It writes a new folder, and switches named in its docstring turn single changes off. The folder that step 26 reads is these 37 tables, hard links to the 35 unchanged files of version 7 (the 33 HDF5 files, `chunks` and `rose_stationxml.zip`) and a new `SHA256SUMS` of the 72 files |
| 26 | `26_burar_response.py` | Not in `run_all.sh`: no instrument response for RO.BURAR BH before 2017-10-05. The station file gives the channel epochs from 2002-08-08 to 2017-10-05 a response that is flat in neither velocity nor acceleration (`docs/SEISBENCH_FORMAT.md`, [Station files and responses](../docs/SEISBENCH_FORMAT.md#station-files-and-responses)). The step removes that response from `rose_stationxml.zip` and keeps the channel epochs and their sensor description. The metadata rows of the traces and noise windows on these epochs become `missing_response`, with empty `trace_unit_physical` and sensitivities. Their rows of `rose_channel_epochs.csv` get `response` = `none`, count their components as without a sensitivity, and get the flag `response_removed`. `SHA256SUMS` gets the new checksums. The later BH channel epochs of the station have no response in the input release. Waveforms, labels, picks, events and splits do not change. With `--link` it writes a complete release folder and checks every line of its `SHA256SUMS` |

Each script's docstring gives its rule and its outputs. The settings that QuakeConsensus fixes (ADLoc, the
station-term loop, the hypoDD gate, grouping and inversion) are copied into `work/adloc.json` and
`work/hypodd.json`.

The depth classes are `vrancea_intermediate` (bulletin depth 60 km or more inside 45.2–46.2° N,
25.9–27.2° E), `vrancea_crustal` (shallower than 60 km inside that box) and `other_crustal` (outside it).

`TRes` in `picks.csv` is `final_arrival` minus the origin time and the travel time on the tables, without
station terms. `station_term` is the ADLoc term of the site and phase, so `TRes - station_term` is the
residual with the term. Picks at stations outside the 203 sites, and rows whose code differs from their
stream, have no `TRes`, `theo_arrival` or `station_term` (472 picks of the run on data version 6). Their
distances and back azimuths are computed.

## The release (step 11)

`11_release.py` writes the product into the layout of the data record, as a new folder (`ROSE_RELEASE_OUT`):
the catalogue and pick table are `catalog.csv` and `picks.csv`, and the earthquake metadata take the 17
columns that depend on the hypocentre from them (`trace_{p,s}_residual_s`, `trace_{p,s}_theoretical_time`,
`path_*` and the `source_*` columns of the origin, the source label and the location statistics). Every other
column, the waveforms and the noise metadata stay as in the input, as hard links. Before it writes, the step
checks that its rules give the 17 columns of the input from the input's own tables.

The hypocentres, picks and labels of the release come from a first build whose scripts are not in this
repository, then step 11, step 18 and step 19. The docstrings of these steps state each rule. Later scripts that
are not in this repository added the response stages of the station files, `rose_channel_epochs.csv` and
`rose_trace_flags.csv` and left out 147 pick rows of one station code made on the record of another station. They
changed no hypocentre, label, split or waveform. Steps 20 to 22 add the location errors and the solutions that
were not adopted, and steps 23 to 26 write the tables of the release. There are no steps 12 to 17.

## Environments

Two Python environments are needed, because PyKonal 0.4.1 is built against NumPy 2 and the ADLoc stack of
the run used NumPy 1:

- `requirements.txt` (Python 3.11): QuakeConsensus with its `pipeline` extra, installed from a clone so that
  `scripts/build_hypodd.sh` is at hand, and the versions of the run. hypoDD also needs gcc and gfortran.
- `requirements-pykonal.txt` (Python 3.12): PyKonal for step 3. `ROSE_PYKONAL_PYTHON` names this Python.

## Run

```bash
export ROSE_RELEASE=/path/to/unpacked/record            # default: data/ of this checkout
export ROSE_PYKONAL_PYTHON=/path/to/pykonal-env/bin/python
export QUAKECONSENSUS_SRC=/path/to/QuakeConsensus      # the clone (default: the editable install)
PYTHON=/path/to/qc-env/bin/python bash relocation/run_all.sh      # or run_all.sh FIRST LAST
```

The tables take 7.3 GB (`ROSE_RELOCATION_TABLES`, default `work/tables`), and ADLoc reads them for every
event, so a local drive is best. On 20 CPUs the tables took 5 min, ADLoc with the
station-term rounds 71 min and hypoDD 46 min (`work/tables.json`, `work/adloc.json`, `work/hypodd.json`);
the other steps take a few minutes each. ADLoc used at most about 14 GB of memory with 20 workers.

`raw_depth_fixed` (1 when the NIEP bulletin gives the depth with error 0.0, that is, fixed by the analyst)
is copied from the release catalogue. It does not enter any rule: the rules of steps 7 and 9 use only the
bulletin origin of the release catalogue (`raw_time`, `raw_lat`, `raw_lon`, `raw_depth`), so the hypocentres
are the same without it. The bulletin file it comes from is not public. For a release catalogue without the
column, `ROSE_FIXED_FLAG` names a CSV with `event_index` and `raw_depth_fixed`.

## Station codes and positions

- The site of a pick is its `station` code. The pick table of the run below has 147 rows whose code differs
  from the station of their stream (`station_id`): BUC on RO.BUC1 (24), BUC1 on RO.BUC (33), SCHL on RO.SCHLR
  (84) and TIR on GE.TIRR (6). They have no single site, so they are not used and have no `TRes`. The
  released pick table leaves them out.
- ADCR (2 picks) is not one of the 203 sites.
- KIV, ANTO and TIR have picks but no waveforms, so the release metadata have no position for them.
  `stations_extra.csv` gives their positions for `gap` and the pick distances. TIR is placed at Tirana,
  although its 6 picks are on stream GE.TIRR.

## Numbers of the run

`summary.py` writes them to `summary.md`. For the run on data version 6, whose hypocentres the later
versions keep (`ROMPLUS` is the bulletin origin, named `bulletin` from data version 8):

| Quantity | Value |
|---|---|
| Events | 19,230 (other_crustal 15,011, vrancea_crustal 1,818, vrancea_intermediate 2,401) |
| Picks in the release | 430,102 |
| Picks used | 429,630 at 203 sites (left out: 147 whose code differs from their stream, 323 outside the grid, 2 at ADCR) |
| Travel-time tables | tt_50f5f4777674.npy, sample SHA-1 fade2c13fa0b |
| ADLoc, located | 19,153 without terms, 19,158 with terms |
| Station terms | 203 sites; P +0.14 s (middle half -0.03 to +0.36), S +0.13 s (middle half -0.19 to +0.52) |
| Median rms, first and last round | 0.525 s, 0.429 s |
| hypoDD starts | ADLoc 16,544, ROMPLUS 2,686 (bulletin: fallback_dz_ge_10km 1,857, fallback_depth_le_1p1km 757, not_located 72) |
| hypoDD | 16,544 entered in 23 groups; 15,774 relocated, 456 not relocated, 237 with erh > 10 km, 77 shallower than 1 km |
| Crustal hypoDD results back to the bulletin | 492 (other_crustal 392, vrancea_crustal 100) |
| Catalogue source | hypoDD 15,282, ROMPLUS 3,178, ADLoc 770 |
| raw_depth_fixed | 0: 15,958, 1: 3,272 |
| hypoDD depth change from the start | median -0.36 km (middle half -1.57 to +0.69) |
| Median TRes_MAE | 0.61 s (release catalogue 0.61 s) |
| Picks with TRes | 429,630 of 430,102 |
| Vrancea intermediate events from hypoDD | 2,071 |
| Events with raw_depth_fixed = 1, by source (only when the column is written) | hypoDD 1,842, ROMPLUS 1,245, ADLoc 185 (ROMPLUS: fallback_depth_le_1p1km 585, fallback_dz_ge_10km 420, back after hypoDD 196, not_located 44) |

The run used the pick table of the release that step 11 wrote (430,102 rows). The pick table after step 19 has
430,060 rows; the 42 rows step 19 removes were picks of the run.
