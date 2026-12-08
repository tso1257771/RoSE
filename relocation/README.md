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
lead from those tables to the files of data version 8.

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
| 12 | `12_growclust_windows.py` | Optional, not in `run_all.sh`: waveform windows of the picks for cross correlation, cut from the event traces of the release |
| 13 | `13_growclust.py` | Optional: GrowClust3D with `quakeconsensus.pipeline.growclust` and its settings (see below) |
| 14 | `14_growclust_compare.py` | Optional: GrowClust3D against hypoDD on the events both relocated |
| 15 | `15_growclust_fit.py` | Optional: the start, hypoDD and GrowClust3D locations against the differential times of the links and of the picks; a hold-out test |
| 16 | `16_geometry_check.py` | Optional: where the relocated catalogues give a better geometry than the bulletin (see below) |
| 17 | `17_fallback_check.py` | Optional: the release against the same catalogue without the fallback to the bulletin hypocentre (see below) |
| 18 | `18_release_fixes.py` | Not in `run_all.sh`: corrections of a release folder, written as a new folder (see below) |
| 20 | `20_hypodd_time_errors.sh` | Not in `run_all.sh`: hypoDD's origin time errors. hypoDD computes them but writes only the location errors to `hypoDD.reloc`; `hypodd_time_error.patch` adds one output file, `hypodd.reloc.et` (event id, origin time error in ms), and changes nothing else. The step builds hypoDD again with the QuakeConsensus patch and this patch, reruns every step 8 run in a copy of its folder (`work/hypodd_et/runs/`), and stops unless `hypodd.reloc`, `.loc`, `.res`, `.src` and `.sta` are byte-identical to those of step 8 |
| 21 | `21_location_errors.py` | Not in `run_all.sh`: location and origin time errors of the released hypocentres as one standard error, `work/location_errors.csv`. hypoDD rows: hypoDD's errors divided by 2.7955 (hypoDD writes them at the 95 % level; `erh` = mean of EX and EY, `erz` = EZ, and the origin time error of step 20). ADLoc rows: ADLoc gives none, so the errors of the linearized problem at ADLoc's final solution, from the picks it used, the station terms and the same tables (the step stops unless it reproduces ADLoc's residuals within 0.001 s); no depth error at the 198 km depth limit. With `--catalog IN --out OUT` it appends `ERH_hypoDD`, `ERZ_hypoDD`, `ERT_hypoDD`, `ERH_ADLoc`, `ERZ_ADLoc`, `ERT_ADLoc` (km, km, s) to a copy of a release event table: the columns of data version 7. Its two functions also take a list of events (step 22) |
| 22 | `22_all_solutions.py` | Not in `run_all.sh`: every solution of each event with its own errors, in a copy of the version 7 event table (40 columns). hypoDD: every relocated event, including the crustal results that step 9 replaced by the bulletin origin; ADLoc: every located event, with the errors of step 21 (no depth error where the depth is at 0 or 198 km). Bulletin: the origin time error, the semi-axes and azimuth of the error ellipse, the depth error and the rms that the NIEP bulletin gives for the origin in `raw_*`, as text (`--bulletin-errors`, a local file read from the bulletin) |
| 23 | `23_native_rates.py` | Not in `run_all.sh`: the sampling rate of every trace and noise window before the build resampled it to 100 Hz, from the header of its raw miniSEED record (the channel response periods only where no raw record is found; none was missing in data version 8). Lists the streams whose raw rate differs from `rose_channel_epochs.csv` |
| 24 | `24_label_snr.py` | Not in `run_all.sh`: the SNR of every label from the released trace with `rose.qc.label_snr_db` (mean removed, 1 Hz high-pass, RMS of the 5 s from the label over the 5 s before, largest of the components without a run of 100 equal samples, in dB; no value for a label less than 10 s after the trace start or less than 5 s before its end). Reads the HDF5 files only |
| 25 | `25_release_tables.py` | Not in `run_all.sh`: the 37 tables of data version 8 from those of version 7, step 22, step 23 and step 24, with the headers of `rose/schema.py` ([`docs/SEISBENCH_FORMAT.md`](../docs/SEISBENCH_FORMAT.md#changes-between-versions) lists every change). Every other cell keeps its text. It writes a new folder, and switches named in its docstring turn single changes off. The folder that step 26 reads is these 37 tables, hard links to the 35 unchanged files of version 7 (the 33 HDF5 files, `chunks` and `rose_stationxml.zip`) and a new `SHA256SUMS` of the 72 files |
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

The hypocentres, picks and labels of data version 6 come from four steps: a first build of data version 6
(its scripts are not in this repository), step 11 on its folder, step 18 on the folder of step 11, and step 19
on the folder of step 18. Step 11 keeps the label rule of the first build, which compares event, stream and
phase but not the station code. Step 18 corrects the release folder and writes a new one:
1. labels and path values only from a pick of the trace's own station code (data version 5 had taken some
   from another station's pick on the same stream: TIR on GE.TIRR, BUC and BUC1 on each other's streams, SCHL
   on RO.SCHLR); traces left without a label removed;
2. the three infinite `final_snr` values written empty;
3. each station's single position and region in the noise rows;
4. `rose_stationxml.zip` from the station folder the build read the sensitivities from (`metadata/stationxml`),
   keeping the old file of a station without one there;
5. sensitivities set to that archive where they differed;
6. traces with a SAC file whose header names another station removed (21 RO.SCHL..HH traces of 2022 whose Z
   file holds the RO.SCHLR record);
7. noise windows without a response given the values of the build's station file, where the earthquake trace
   of the same station and band nearest in time has the same values.
Its docstring states each rule and the files it writes. It needs `--sac-dir` (the SAC archive) and
`--stationxml-dir`.

Step 19 (`19_release_final.py`) writes the last folder from the folder of step 18:
1. the pick rows of the event and stream of each trace that step 18 removed for a component file of another
   station are removed (42 rows of RO.SCHL..HH), and `Nsta`, `Npha`, `gap`, `TRes_MAE` and `TRes_MAD` of
   their events (21) are recomputed by the rules of step 9 (the run checks that the rules give these columns
   of every event of its input), with the five `source_*` columns of their traces; the hypocentres stay;
2. at the 33 stations whose station file comes from the version 5 archive: the stations listed in
   `release_final_operator_files.csv` (where the release holds the operator's counts, by a comparison with the
   operator's waveforms) get the operator's station file (`--operator-dir`, from the FDSN station services) in
   `rose_stationxml.zip`, and their rows the values of that file; at the others a row has a sensitivity only
   where the archive file and the operator's file agree within 0.1 % on all three components at the trace
   start. The other rows are `missing_response`;
3. the noise windows listed in `release_final_noise_removed.csv` are removed, each with its reason: the two
   IU.ANTO windows, whose horizontals are channels 1 and 2 (azimuths 196 and 286 degrees), and four
   RO.SCHL..HH windows that do not meet the noise selection rules once those picks are removed.
It writes `build/release_final.json`, `build/release_final_cells.csv`, `build/release_final_removed.csv` and a new
`rose_stationxml.zip`. It needs `--operator-dir`, `--operator-files` and `--noise-remove`.

Three changes between the folder of step 19 and the data version 6 record were made by scripts that are not in
this repository. No hypocentre, label, split or waveform changed:
1. the station files have response stages where another StationXML of the same channel epoch gives them,
   except at RO.NEHR HH, and the response columns of the metadata follow them, with the new list
   `rose_channel_epochs.csv` ([`docs/SEISBENCH_FORMAT.md`](../docs/SEISBENCH_FORMAT.md#station-files-and-responses));
2. `rose_trace_flags.csv` is new;
3. 147 pick rows of one station code made on the record of another station are removed (430,060 to 429,913
   rows), and `Nsta` and `Npha` of their 79 events are recomputed, with `source_nsta` and `source_npha` of
   their 4,165 traces.

Data version 7 adds the errors of step 21 to the event table, and data version 8 is the output of steps 25 and
26.

## Inputs of steps 12 to 17 (optional)

These steps did not enter the release. They read the data record, files of this folder, the outputs of
`run_all.sh` (steps 1 to 9, in `ROSE_RELOCATION_OUT`) and of the optional steps before them. All but step 14
import QuakeConsensus, which is not public yet, and steps 16 and 17 read tables that are not public. The
number in parentheses is the step that writes the file.

| Step | From the data record or this repository | From earlier steps | Not public |
|---|---|---|---|
| 12 | `Enhanced_ROMPLUS_picks.csv`, `rose/metadata*.csv`, `rose/waveforms*.hdf5` | `work/sites.csv` (1) | QuakeConsensus |
| 13 | `Enhanced_ROMPLUS_picks.csv`, `koulakov2010_table2.csv` (with `--travel-times trace`) | `work/sites.csv`, `work/seeds.csv` (1), `work/velocity.npz` (2), the tables with `fingerprint.json` and `sites_xyz.csv` (3), `work/starts.csv` (7), `catalog.csv` (9), the windows (12) | QuakeConsensus, and GrowClust3D.jl installed with QuakeConsensus's `scripts/install_growclust3d.sh` (`--install`) |
| 14 | `fig05_relocate.out`, written by `paper/run_all.sh` from the event table of the data record | `work/starts.csv` (7), `hypodd_events.csv` (8), `catalog.csv` (9), the run folders (13) | none |
| 15 | none | `work/picks_input.csv`, `work/seeds.csv` (1), `sites_xyz.csv` (3), `work/starts.csv` (7), `hypodd_events.csv` (8), `catalog.csv` (9), a run folder and the table link `growclust_table/` (13), with `--holdout` also the run on every site (13) | QuakeConsensus |
| 16 | none | `folds`: the run `starts-stream` (13). `score`: also `work/starts.csv` (7), `hypodd_events.csv` (8), `catalog.csv` (9), the table link of that run (13), `folds.json` (16) and the four runs without a fold (13) | QuakeConsensus, the ISC tables of `--isc` (`matched.csv` and `isc_origins_parsed.csv`: the events matched to the ISC Bulletin), the EDRP90 focal mechanisms of `--fm` |
| 17 | `Enhanced_ROMPLUS_picks.csv` | `work/sites.csv` (1), `work/velocity.npz` (2), the tables (3), `adloc_catalog.csv` (4), `work/starts.csv` (7), `hypodd_events.csv` (8), `catalog.csv` (9), the run `starts-stream` and its table link (13) | QuakeConsensus, the ISC table of `--isc` (`matched.csv`), the Wadati origin times of `--wadati` (`wadati.csv`), the per-event table of an earlier run of the method (`--earlier-run`, `outside_rule_by_event.csv`) |

## GrowClust3D (steps 12 to 15, optional)

GrowClust3D joins events into clusters by the similarity of their waveforms and relocates each cluster from
differential times measured by cross correlation. Steps 12 and 13 run it with `quakeconsensus.pipeline.growclust`
and its settings, unchanged, as notebook 10 of QuakeConsensus does: each event is paired with its 20 nearest
events within 10 km; windows of 3 s from 0.3 s before the pick, filtered from 2 to 15 Hz, are correlated over lags
up to 0.5 s; a link needs a coefficient of 0.4, and a pair needs 4 links within 0.1 s of its median lag;
GrowClust3D joins two clusters when the joined cluster fits its differential times with an rms of 0.2 s or less.
The travel times are the tables of step 3, written as NonLinLoc grids. An event that joins no cluster keeps its
input location. The release does not use the result.

The events are those that start from their ADLoc location with station terms (step 7, 16,544 events); the
others keep their location, as in hypoDD. A run starts from those starts (`--start starts`, the input of
notebook 10 and of hypoDD) or from the relocated catalogue (`--start catalog`, after hypoDD; 492 of these events
are there at their bulletin origin, by the rule of step 9).

Three differences from notebook 10:

- The windows are cut from the event traces of the release (about 2 min each), not from day records, and the
  rule of 5 s from the end of the record applies to the ends of the trace.
- growclust takes every window of a site from one instrument, the stream with the most picks, so that the two
  windows of a link come from one instrument (`--instrument site`). The release holds, for an event at a site,
  the trace of the picked stream (of two streams for 70 picks), and at some sites two streams were picked in the
  same months (GZR: BH and HH, event by event, through 2023). With `--instrument stream` an event takes the
  window of its picked stream, and two windows are correlated only when they come from the same stream.
- The travel times come from the tables of step 3, on a 3 km grid; notebook 10's tables are on a 1 km grid.
  GrowClust3D interpolates the grids linearly.

GrowClust3D.jl is installed with `scripts/install_growclust3d.sh` of QuakeConsensus into a folder outside both
repositories (`--install`). The grids of the 163 sites with links in the three runs below take 5.9 GB beside
the tables.

Run on data version 6 (`work/growclust/<start>-<instrument>/summary.json`, `work/growclust/compare.json`).
Step 12 gave windows for 416,385 of the 429,630 picks; 12,518 have no trace at their site in the release, and
732 windows lie within 5 s of a trace end. The check is that of notebook 10: of the links whose predicted
differential time exceeds 0.3 s, the percentage whose measured value has the predicted sign.

| | starts, stream | catalog, stream | starts, site |
|---|---|---|---|
| Picks with a window of the instrument | 373,553 | 373,553 | 318,903 |
| Event pairs with links | 46,397 of 190,731 | 52,121 of 193,842 | 41,606 of 190,731 |
| Links (P, S) | 289,330 (138,337, 150,993) | 332,352 (158,160, 174,192) | 252,121 (120,040, 132,081) |
| Links from sites beyond 80 km | 37.5 % | 35.2 % | 38.1 % |
| The same, links of Vrancea intermediate-depth events | 65.4 % | 64.8 % | 63.9 % |
| Predicted sign, P and S | 91.1 %, 86.2 % | 94.2 %, 90.7 % | 91.0 %, 86.1 % |
| Relocated in clusters of 2 or more | 8,514 in 1,151 clusters | 9,250 in 1,107 clusters | 7,821 in 1,054 clusters |
| Largest cluster | 2,920 | 3,475 | 2,976 |
| Median rms of the differential times, P and S | 0.02 s, 0.03 s | 0.02 s, 0.02 s | 0.02 s, 0.03 s |
| Median bootstrap error, horizontal and vertical | 0.47 km, 0.43 km | 0.38 km, 0.35 km | 0.47 km, 0.43 km |
| Relocated by both GrowClust3D and hypoDD | 8,495 | 9,236 | 7,804 |
| Median epicentral distance, hypoDD to GrowClust3D | 1.00 km | 0.79 km | 0.98 km |
| Median depth, GrowClust3D minus hypoDD | +0.28 km | −0.01 km | +0.33 km |
| Gorj, same events: depth MAD (start, hypoDD, GrowClust3D) | 1.42, 0.98, 0.78 km | 1.44, 0.98, 0.70 km | 1.42, 0.95, 0.76 km |
| Vrancea, same events: across strike MAD (start, hypoDD, GrowClust3D) | 3.95, 3.69, 3.73 km | 3.99, 3.67, 3.73 km | 3.91, 3.63, 3.74 km |

The MADs are those `paper/fig05_relocate.py` prints for Fig. 6 of the paper (1.4826 times the median absolute
deviation, on its two sections), here on the events both relocated; step 14 first checks that it gives the numbers
of `paper/fig05_relocate.py` for the relocated
catalogue. The `catalog` run starts from hypoDD's locations, so its distance to hypoDD is a shift from its own
input, not a comparison of two independent relocations.

In the Gorj section the GrowClust3D depths gather into flat bands around a sharp mode near 20 km. Most of the Gorj events in clusters belong to one cluster (3,465 of 3,748 in the `catalog`
run, 2,917 of 3,608 in the `starts, stream` run). The bands do not come from the 3 km grid. The Gorj events
relocated alone with the grid and with GrowClust3D's own 1-D ray tracing of the same model (`--travel-times
trace`, tables every 0.5 km in depth) lie a median 0.100 km apart in epicentre and 0.079 km in depth (3,570
events relocated by both runs, depth correlation 0.949), with the same bands. The share of depths within
0.05 km of a grid node is no test here, because the start depths also fall below the share for depths spread
evenly (3.1 % against 3.3 %). Whether the bands are structure or come from the clustering and relocation is not
tested. Without one of the three sites of the hold-out test below the Gorj depths move a median 0.181 to 0.265 km and spread more (depth MAD 0.87 to 0.95 km against 0.79 to 0.80 km with every site, on the same events; within 0.5 km of the median depth 42.0 to 44.8 % against 47.3 to 48.2 %).

Step 15 scores the start, hypoDD and GrowClust3D locations against the differential times of the links and of
the picks of the same pairs, each location set with its own origin times and the travel times of step 3. It
first reproduces the rms GrowClust3D printed (`starts, stream`: P 0.0951 s, S 0.1262 s). With the settings of
growclust every link enters GrowClust3D's relocation; `rmin` and `delmax` only choose the links of the printed
rms. Median absolute residual of the `starts, stream` run, on the pairs whose two events both methods relocated
(36,607 of 46,397 pairs with links), P and S:

| | start | hypoDD | GrowClust3D |
|---|---|---|---|
| Links, Gorj | 0.0716, 0.0919 s | 0.0464, 0.0531 s | 0.0138, 0.0152 s |
| Links, Vrancea intermediate depth | 0.1043, 0.1631 s | 0.0800, 0.1256 s | 0.0335, 0.0738 s |
| Links, other | 0.1659, 0.2382 s | 0.1111, 0.1462 s | 0.0228, 0.0313 s |
| Links less the pair's median, Gorj | 0.0375, 0.0621 s | 0.0268, 0.0379 s | 0.0114, 0.0117 s |
| Links less the pair's median, Vrancea intermediate depth | 0.0530, 0.1302 s | 0.0399, 0.0914 s | 0.0236, 0.0565 s |
| Links less the pair's median, other | 0.0832, 0.1685 s | 0.0578, 0.1027 s | 0.0153, 0.0211 s |
| Picks, Gorj | 0.1116, 0.1234 s | 0.0750, 0.0736 s | 0.0783, 0.0897 s |
| Picks, Vrancea intermediate depth | 0.1526, 0.2602 s | 0.1233, 0.2201 s | 0.1356, 0.2600 s |
| Picks, other | 0.2464, 0.3382 s | 0.1938, 0.2500 s | 0.2351, 0.3460 s |
| Picks less the pair's median, Gorj | 0.0898, 0.1129 s | 0.0700, 0.0710 s | 0.0697, 0.0822 s |
| Picks less the pair's median, Vrancea intermediate depth | 0.1347, 0.2515 s | 0.1164, 0.2184 s | 0.1180, 0.2417 s |
| Picks less the pair's median, other | 0.2114, 0.3217 s | 0.1811, 0.2456 s | 0.1979, 0.3135 s |

Each method fits its own data best: GrowClust3D the cross-correlation times, hypoDD the pick differential times.
A link's differential time is the pick difference corrected by the lag, so the two are not independent. The lags
of a pair share a common part, which acts like a change of origin time: GrowClust3D takes it into its origin
times, hypoDD does not. The rows "less the pair's median" remove, for each location set, each pair's median
residual over its times of that kind (pairs with one such time left out). As a test on data GrowClust3D did not
fit, the Gorj events were relocated again without each of the three sites with the most links in the Gorj run
(`--drop-sites`), and that site's cross-correlation times were scored (`15_growclust_fit.py --holdout`), as they
are and less the pair's median residual over its links at the other sites. Median absolute residual, P and S:

| Site left out | start | hypoDD | GrowClust3D, all sites | GrowClust3D, without the site |
|---|---|---|---|---|
| LELR | 0.0577, 0.0748 s | 0.0381, 0.0481 s | 0.0114, 0.0177 s | 0.0208, 0.0336 s |
| LELR, less the pair's median | 0.0565, 0.0792 s | 0.0360, 0.0505 s | 0.0141, 0.0206 s | 0.0218, 0.0324 s |
| DBRR | 0.0588, 0.0650 s | 0.0426, 0.0440 s | 0.0216, 0.0104 s | 0.0303, 0.0228 s |
| DBRR, less the pair's median | 0.0472, 0.0615 s | 0.0363, 0.0454 s | 0.0238, 0.0120 s | 0.0293, 0.0218 s |
| PTSR | 0.0626, 0.0981 s | 0.0400, 0.0513 s | 0.0127, 0.0188 s | 0.0240, 0.0525 s |
| PTSR, less the pair's median | 0.0673, 0.1102 s | 0.0379, 0.0565 s | 0.0153, 0.0218 s | 0.0255, 0.0533 s |

Every relocated event has at least 4 links to other events of its cluster (a pair needs 4 links; median 22).
Outside Gorj and the Vrancea intermediate-depth events, 1,560 of the 3,566 relocated events have up to 7 such
links and 1,089 are in clusters of two. GrowClust3D's settings were chosen for a dense local network, and most
links of the Vrancea intermediate-depth events come from sites beyond 80 km, which its printed rms leaves out
but its relocation uses.

```bash
G=outputs/relocation/work/growclust
GC3D=/path/to/GrowClust3D
python relocation/12_growclust_windows.py                       # 0.76 GB of windows
python relocation/13_growclust.py --start starts --instrument stream --install $GC3D
python relocation/13_growclust.py --start catalog --instrument stream --install $GC3D
python relocation/13_growclust.py --start starts --instrument site --install $GC3D
python relocation/15_growclust_fit.py $G/starts-stream
# the Gorj events alone: with the grid, with 1-D ray tracing, and without each of three sites
python relocation/13_growclust.py --start starts --events gorj --tag gorj-grid --install $GC3D
python relocation/13_growclust.py --start starts --events gorj --travel-times trace --tag gorj-trace --install $GC3D
for s in LELR DBRR PTSR; do
  python relocation/13_growclust.py --start starts --events gorj --drop-sites $s --tag gorj-grid-without-$s --install $GC3D
  python relocation/15_growclust_fit.py $G/starts-stream-gorj-grid-without-$s --holdout $G/starts-stream-gorj-grid
done
python relocation/14_growclust_compare.py $G/starts-stream $G/catalog-stream $G/starts-site \
  $G/starts-stream-gorj-grid $G/starts-stream-gorj-trace \
  --pair $G/starts-stream-gorj-grid $G/starts-stream-gorj-trace --pair $G/starts-stream $G/starts-stream-gorj-grid \
  --pair $G/starts-stream $G/starts-site \
  $(for s in LELR DBRR PTSR; do echo --pair $G/starts-stream-gorj-grid $G/starts-stream-gorj-grid-without-$s; done)
```

The Gorj runs here were given the same 4,265 events as a file (`--events`). Each run of step 13 on all events took
about 1 min for the links and 2.8 to 3.5 min for GrowClust3D on 16 threads; a Gorj run took 1.1 to 2.6 min for
GrowClust3D.

## Geometry against the bulletin (step 16, optional)

`16_geometry_check.py` asks where the relocated locations give a better geometry than the bulletin. Units
fixed before any result: four regions (the Gorj box of Fig. 6 of the paper, Vrancea intermediate depth, Vrancea crustal, other
crustal) and 0.5° cells of the bulletin epicentre. Only events a program relocated and kept count (the rule of step
9); elsewhere a catalogue holds the ADLoc start or the bulletin origin. The cross-correlation links exist for 12,611
of the 19,230 events (5,692 of the 10,746 other crustal ones), all with an ADLoc start; the others, including the
2,686 bulletin starts, are not judged. The unit is the distinct pair. A verdict needs 20 pairs, 10 events and a 95 %
bootstrap interval of the median paired difference that excludes 0.

**Relative geometry.** The links of the `starts, stream` run, less each pair's median residual, so origin times and
the part of the model common to a pair cancel. The sites with links are dealt into four folds; GrowClust3D is run
again without each fold (6,367 to 7,387 events relocated, against 8,514 with every site), and the links at that
fold's sites are scored. Each link is held out once; a pair's value pools its held-out links. GrowClust3D without the
fold has not seen them. hypoDD, the start and the bulletin used picks at those sites (RoSE's, or NIEP's) but not the
lags, so none of them is held out. The bulletin is scored with the travel times of step 3, not with NIEP's model.
The links were made for the 20 nearest events within 10 km of each start, which favours the start's family; every
verdict below holds on the pairs that are also within 10 km in the bulletin. Median absolute residual per pair and
the share of pairs the catalogue fits better:

| Held-out links | pairs (events) | bulletin | catalogue | catalogue better |
|---|---|---|---|---|
| hypoDD, all | 44,542 (11,991) | 0.238 s | 0.088 s | 81 % |
| hypoDD: Gorj / Vrancea intermediate / Vrancea crustal / other crustal | 20,791 / 10,258 / 1,870 / 11,623 | 0.196 / 0.215 / 0.448 / 0.375 s | 0.057 / 0.099 / 0.214 / 0.204 s | 87 / 81 / 75 / 73 % |
| hypoDD: crustal pairs with a fixed bulletin depth (Vrancea / other) | 225 / 3,078 | 0.479 / 0.421 s | 0.188 / 0.245 s | 82 / 71 % |
| GrowClust3D without the sites, all | 34,622 (7,932) | 0.213 s | 0.075 s | 78 % |
| GrowClust3D without the sites: Gorj / Vrancea intermediate / Vrancea crustal / other crustal | 19,078 / 8,201 / 979 / 6,364 | 0.195 / 0.200 / 0.360 / 0.310 s | 0.055 / 0.088 / 0.226 / 0.207 s | 82 / 79 / 69 / 66 % |
| start (ADLoc), all | 45,415 (12,484) | 0.241 s | 0.140 s | 72 % |

Every region, both depth subsets and the bulletin-neighbour control give "catalogue better" for hypoDD, GrowClust3D
without the sites and the start. Of the 0.5° cells, hypoDD is better in 40, with no clear difference in 1 and 45
cells too small to judge; GrowClust3D without the sites 25, 7 and 32; the start 32, 12 and 42. GrowClust3D without
the sites against hypoDD on the same pairs: no clear difference overall (0.074 against 0.073 s); GrowClust3D better
in Vrancea intermediate, hypoDD better in Vrancea crustal and other crustal.

**Absolute geometry**, which relative relocation does not fix:

- Vrancea intermediate-depth events with an ISC depth-phase depth: against EHB (35 events) the bulletin is a median
  2.8 km shallower, the hypoDD catalogue 3.26 km and the GrowClust3D catalogue 3.35 km deeper; against ISC pP (29)
  −3.0, +1.58 and +2.10 km. No clear difference in absolute error either way.
- The hypoDD results the release kept, against the bulletin hypocentre, with the measures of step 17 (share of
  events where hypoDD fits better, on RoSE's picks and the Koulakov tables; mean |TRes| / with the origin time
  refit / near-station S−P / Wadati origin time): Vrancea
  intermediate (1,965) 81 / 74 / 76 / 60 %; Vrancea crustal (1,431) 43 / 31 / 36 / 76 %, the bulletin better on
  three of four; other crustal including Gorj (11,780) 82 / 68 / 56 / 62 %, close to even on the measures without
  our origin time. GrowClust3D was not scored this way.
- ISC explosions located by KRSZO or BEO, grouped by those agencies' epicentres (10 groups, 451 events; 427 of the
  517 flagged events are KRSZO `sx`, suspected). On the 384 events hypoDD relocated, the median distance from the
  group's median epicentre falls from 2.37 to 1.54 km (better for 72 % of events); on the known explosions alone
  (`km`, `kx`; 4 groups, 55 events) from 2.61 to 1.44 km. On the GrowClust3D relocated events no clear difference
  (215 events: 1.76 against 1.84 km; known: 26 events): each group's events fall into 2 to 34 GrowClust3D clusters,
  and GrowClust3D does not move clusters against each other. No catalogue puts the explosions near the surface:
  median depth 5.8 km in the bulletin and 8.06 km in hypoDD for every flagged event, 8.6 and 5.71 km for the known
  ones.

Shapes, a description and no verdict (40 GrowClust3D clusters of 20 or more events relocated by both programs): the
median thickness (smallest principal axis) is 1.01 to 2.04 km in the bulletin and 0.49 to 1.42 km at the relocated
locations, by region. Focal mechanisms: 13 clusters of 30 or more events have an EDRP90 mechanism with an
uncertainty under 25° (8 Vrancea intermediate, 3 Gorj, 2 other crustal), too few for a plane test, which is not
built.

```bash
python relocation/16_geometry_check.py folds          # work/geometry_check/folds.json
for k in 0 1 2 3; do
  python relocation/13_growclust.py --start starts --instrument stream --drop-sites "$(python -c "import json;print(','.join(json.load(open('outputs/relocation/work/geometry_check/folds.json'))['fold$k']['sites']))")" --tag fold$k --install $GC3D
done
python relocation/16_geometry_check.py score          # check.json, units.csv, shapes.csv, pairs.csv.gz, geometry_check.png
```

Each fold run took about 3.3 min on 16 threads.

## Without the fallback to the bulletin (step 17, optional)

`17_fallback_check.py` asks whether the release would be better if no event fell back to the bulletin hypocentre:
codes 0 and 5 would take the hypoDD result, codes 1, 3 and 4 the free ADLoc solution (hypoDD never ran on 3 and 4),
code 2 keeps the bulletin. Measures: near-station S−P (`sp_near`), TRes with the origin time refit, the Wadati
origin time, mean TRes (no vote). The step reads the results of an earlier run of the same method (`--earlier-run`,
not in this repository) and first reproduces them on its 15,774 hypoDD results. Verdict
per group: 95 % bootstrap interval of the median paired difference over events; the summary in `groups.csv` follows
the rule fixed in the script (vote of `sp_near`, refit and Wadati).

None of the three can show that our location is better than the bulletin: S−P and refit use our model, which ADLoc
and hypoDD fit by construction, and the Wadati time agrees with any fit of these picks with Vp/Vs near 1.71 (other
crustal) and is earlier than every catalogue for Vrancea events. They can show where our location is worse. Independent of the
fit: ISC depths and ISC explosion types (true depth near 0 km; 427 of the 517 are KRSZO "suspected").

| Release code (events) | Would become | Against the alternative, in our model (`sp_near` alternative / bulletin, s) | Independent |
|---|---|---|---|
| 5: hypoDD result fails the depth rule (492) | hypoDD | Vrancea crustal (98): every measure, 0.915 / 0.418; other crustal (377): none | 7 explosions: hypoDD 13.6 km, bulletin 2.2 km (median) |
| 3: ADLoc 10 km or more from the bulletin depth (1,857) | ADLoc | Gorj, free depth (41): S−P and refit, 0.929 / 0.318; Vrancea crustal, free (114): S−P, 0.822 / 0.565; other crustal, Vrancea intermediate: none | 51 explosions: ADLoc 18.1 km, bulletin 5.9 km; Vrancea intermediate ISC-EHB (5): ADLoc +6.5 km, bulletin −3.9 km; 218 crustal at ADLoc's 0 km bound |
| 4: ADLoc 1.1 km or shallower (757) | ADLoc | other crustal, free (153): S−P, 0.396 / 0.324; Vrancea crustal, fixed (47): S−P, 0.756 / 0.600 | 562 at the 0 km bound; 19 explosions: ADLoc 0 km, bulletin 5.0 km; 79 % at 06–15 UTC (code 0: 54 %) |
| 0: hypoDD kept (15,282) | (unchanged) | Vrancea crustal (1,431): S−P and refit in every depth-difference bin, 0.713 / 0.639 (free depth); elsewhere none | 432 explosions: hypoDD 8.1 km, bulletin 5.8 km; Vrancea intermediate ISC: no clear difference |
| 1: ADLoc start kept (770) | (unchanged) | none | — |

- Vrancea crustal: the ADLoc starts of the kept hypoDD results do not lose to the bulletin (`sp_near` 0.628
  against 0.641 s), but the hypoDD move does.
- Crustal depths below 40 km: code 3 ADLoc 41 of 1,574 (bulletin 16); the others ADLoc 1,356 have a median of 20.1 km.
- Relative geometry of code 5: 262 of the 492 have links (692 pairs). Less the pair median, 0.374 s at the release
  positions (the event at the bulletin, its neighbours relocated) against 0.145 s at the hypoDD positions (81 % of
  pairs; Vrancea crustal 0.385 against 0.126 s): a reverted event no longer sits correctly among its relocated
  neighbours. This does not show that the hypoDD positions are right.
- `by_event.csv.gz` has every event's measures; a single event's comparison is noisy, the groups are the result.

```bash
python relocation/17_fallback_check.py    # work/fallback_check/check.json, groups.csv, by_event.csv.gz
```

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
- ADCR (2 picks) is not one of the 203 sites. The site list comes from a comparison with a 3-D model that had
  no grid for ADCR, and it is kept so that the travel-time tables stay the same.
- KIV, ANTO and TIR have picks but no waveforms, so the release metadata have no position for them.
  `stations_extra.csv` gives their positions for `gap` and the pick distances. TIR is placed at Tirana,
  although its 6 picks are on stream GE.TIRR.

## Numbers of the run

`summary.py` writes them to `summary.md`. For the run on data version 6, whose hypocentres data versions 7 and 8
keep (`ROMPLUS` is the bulletin origin, named `bulletin` from data version 8):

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

Run on the data version 6 release as step 11 wrote it, steps 1 and 9 give the same step 1 files and the
release's catalogue and pick table byte for byte, and step 11 gives its 24 files and `SHA256SUMS` byte for
byte.
