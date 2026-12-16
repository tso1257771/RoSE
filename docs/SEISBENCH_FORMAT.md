# RoSE file formats

This page describes the files of data version 8 of the RoSE data record: their
layout, their columns and the rules behind the values.
[`DATASET.md`](DATASET.md) gives the content of the dataset and its numbers.
[Changes between versions](#changes-between-versions) lists what differs in
earlier versions and translates their column names.

## Files of the data record

| File | Content |
|---|---|
| `chunks` | Chunk names, one per line |
| `metadata{YEAR}.csv`, `waveforms{YEAR}.hdf5` | Earthquake traces of one year, chunk `{YEAR}` (2014 to 2024) |
| `metadata{YEAR}b.csv`, `waveforms{YEAR}b.hdf5` | Earthquake traces added in data version 6, chunk `{YEAR}b` |
| `metadatanoise{YEAR}.csv`, `waveformsnoise{YEAR}.hdf5` | Noise windows, chunk `noise{YEAR}` ([Noise chunks](#noise-chunks)) |
| `Enhanced_ROMPLUS_catalog.csv` | [Event table](#event-table) |
| `Enhanced_ROMPLUS_picks.csv` | [Pick table](#pick-table) |
| `rose_stationxml.zip` | Station files ([Station files and responses](#station-files-and-responses)) |
| `rose_channel_epochs.csv` | [Channel epoch list](#channel-epoch-list) |
| `rose_trace_flags.csv` | [Trace flag list](#trace-flag-list) |
| `SHA256SUMS` | Checksums of the other files |

Put `chunks` and the metadata and waveform files in one folder and pass it
to `RoSE`, for example `data/rose/`. `rose.convert.convert_all` writes this
folder from the native HDF5 files ([`DATASET.md`](DATASET.md#native-hdf5-schema)).

Two rules hold for every table:

* Every time is written `YYYY-MM-DDTHH:MM:SS.ffffff`, in UTC, without a zone
  letter.
* A missing value is an empty cell. No column uses `-1` as a code.

## Waveform files

```
/data/bucket0    shape (B, 3, W)  float32   B traces, ZNE stacked, length W
/data/bucket1    ...
...
/data_format/component_order        b'ZNE'
/data_format/dimension_order        b'CW'
/data_format/sampling_rate          100.0
/data_format/measurement            b'counts' | b'physical'
/data_format/unit                   b'counts' | b'M/S' | b'M/S**2'
/data_format/instrument_response    b'raw' | b'removed'
```

The released files store counts, with the components in the order Z, N, E,
which PhaseNet, EQTransformer and PickBlue read without reordering. The
converter neither resamples nor trims the waveforms. `trace_sensitivity_{e,n,z}`
and `trace_unit_physical` convert counts to physical units.

Each row of a metadata file has `trace_name = "bucket{i}$row,:3,:N"`, which
SeisBench uses to cut the trace out of the bucket array. The default
`GeometricBucketer` puts traces of similar length into one bucket (one HDF5
dataset), which adds a little zero padding and makes random reads fast. With
`bucket_size=1024` a chunk has about 30 buckets. A trace alone in its bucket (14 traces) is stored as
its own dataset, and its `trace_name` is that dataset's name,
`{source_id}_{NET.STA.LOC.BAND}`. The same `trace_name` occurs in several
chunks. `trace_chunk` and `trace_name` together address one waveform, and
`trace_name_original` names one trace.

## Metadata columns

### Trace

| Column | Description |
|---|---|
| `trace_name` | SeisBench bucket address |
| `trace_name_original` | `{source_id}_{NET.STA.LOC.BAND}`, with `_pre100` or `_pre200` added for a noise window. It names one trace in every chunk |
| `trace_chunk` | Chunk name, as in the file name: the year, `{YEAR}b` or `noise{YEAR}`. Read it as text |
| `trace_start_time` | UTC time of sample 0 |
| `trace_sampling_rate_hz` | 100.0 |
| `trace_dt_s` | 0.01 |
| `trace_npts` | Number of samples |
| `trace_category` | `earthquake_local`, or `noise` for a noise window |
| `trace_component_order` | `ZNE` |
| `trace_native_sampling_rate_hz` | Sampling rate (Hz) of the raw record before the build resampled it to 100 Hz, from the header of the raw miniSEED record: `20.0`, `40.0`, `50.0`, `100.0` or `200.0` ([Sampling rates](#sampling-rates)) |
| `split` | `train`, `dev` or `test` ([Chunks and splits](#chunks-and-splits)) |

### Labels

| Column | Description |
|---|---|
| `trace_p_arrival_sample`, `trace_s_arrival_sample` | Sample index of the label on the trace, empty without a label. A negative value is a label shortly before the trace start. 51 P labels lie 5 to 15 ms before the trace start, where the sample would be `-1`: their sample is empty, their time is kept, and `trace_p_in_window` is False |
| `trace_p_arrival_time`, `trace_s_arrival_time` | Label time, UTC (`final_arrival` of the pick table) |
| `trace_p_status`, `trace_s_status` | `manual` (analyst time) or `repick` (RED-PAN-60s time, or for some P labels the time of the AIC minimum, see `trace_p_repick_method`) |
| `trace_p_repick_method` | `aic` where the RED-PAN P time was replaced by the time of the AIC minimum on the vertical component (22,099 labels), `redpan` for the other repicked P labels (57,597), empty for analyst labels and for 3 repicked P labels whose method is not recorded |
| `trace_p_snr_db`, `trace_s_snr_db` | SNR of the label in dB, one decimal ([Label SNR](#label-snr)). Empty for a label outside the trace, less than 10 s after the trace start or less than 5 s before its end, and for 2 S labels without a component that counts (rule 4 below) |
| `trace_p_in_window`, `trace_s_in_window` | True when the label lies inside the trace |
| `trace_p_residual_s`, `trace_s_residual_s` | Label time minus theoretical time, s (`TRes` of the pick table) |
| `trace_p_theoretical_time`, `trace_s_theoretical_time` | Origin time plus the travel time on the tables of the 1D model used for the relocation, from the released hypocenter, without station terms, UTC |
| `trace_p_manual_time`, `trace_s_manual_time` | Analyst time, UTC, where one exists (`manual_arrival` of the pick table) |

The label of a trace is the row of `Enhanced_ROMPLUS_picks.csv` with the same
event, stream (`station_id`) and phase. The [Pick table](#pick-table) gives the
rule that chose each time.

#### Label SNR

`rose.qc.label_snr_db` computes `trace_p_snr_db` and `trace_s_snr_db` from the
released trace:

1. Each component of the trace (3 × `trace_npts` counts) has its mean removed
   and a 4th order Butterworth high-pass filter at 1 Hz applied in one forward
   pass over the whole trace, without a taper.
2. The noise window is the 500 samples before the label sample, and the signal
   window the 500 samples from it.
3. A value is given only if the label lies at least 10 s after the trace start
   and at least 5 s before its end (233 P and 2 S labels lie closer).
4. A component counts only if neither window holds 100 or more equal samples
   in a row before the filter (padding, a dead channel) and its noise RMS is
   above zero.
5. The value is 20 log10 of the largest RMS ratio of the components that
   count, with one decimal.

202,304 P and 214,179 S labels have a value. The medians are 10.2 dB and
9.3 dB. 875 values exceed 60 dB (852 P, 23 S). The largest, 104.2 dB, is an S
label whose signal window holds a spike of one sample. Each of the 875 labels
falls in the first of these groups that it meets: 71 lie on traces listed in
`rose_trace_flags.csv`, 6 have a signal window with a spike of 3 samples or
fewer above half its peak, 24 have one component whose ratio is 30 times that
of the median component (16 of the 23 S labels), 38 have a noise window 10
times quieter than the 20 s before it, 715 (all P) have ratios within a factor
of 10 on all three components, and 21 remain, whose components differ by more
than a factor of 10 without one of them dominating. The 715 are records of
larger events (median magnitude 4.6) whose noise above 1 Hz is low (2 to 120
counts RMS, 5 to 95 % range). 69 values lie below −10 dB (42 P, 27 S, 61 of
them analyst labels). Their noise window is louder than the signal window.

The release applies no minimum SNR. Every earthquake trace with a label is
kept, and users set their own threshold. The larger of the two label SNR
values of a trace is below 0 dB for 979 of the 222,433 earthquake traces
(0.4 %), below 3 dB for 12,789 (5.7 %) and below 6 dB for 37,019 (16.6 %).
To keep the traces with a label of 6 dB or more:

```python
data = RoSE(path)
m = data.metadata
data.filter(m[["trace_p_snr_db", "trace_s_snr_db"]].max(axis=1) >= 6, inplace=True)
```

### Units and instrument response

| Column | Description |
|---|---|
| `trace_units` | Unit of the stored samples, always `counts` |
| `trace_unit_physical` | `M/S` or `M/S**2`, empty without a sensitivity |
| `trace_sensitivity_e`, `trace_sensitivity_n`, `trace_sensitivity_z` | Divisor from counts to physical units: the instrument sensitivity of the channel epoch of the station file in `rose_stationxml.zip` at the start time of that component |
| `trace_status_physical` | `ok` (sensitivity on all three components), `partial_response` or `missing_response` (no sensitivity) |
| `trace_missing_response_components` | Components without a sensitivity, separated by commas |

`RoSE.get_sample_physical(idx)` divides by the sensitivities in one call and
raises an error for a trace without a response, so such traces can be filtered
or skipped. [Station files and responses](#station-files-and-responses) gives
the sources of the sensitivities.

### Path

| Column | Description |
|---|---|
| `path_back_azimuth_deg` | Back azimuth: the azimuth from the station to the source, the sense ObsPy's rotation routines expect. 3 decimals |
| `path_ep_distance_km` | Epicentral distance, 3 decimals |
| `path_hyp_distance_km` | Hypocentral distance, from the depth plus the station elevation, 3 decimals |

### Station

| Column | Description |
|---|---|
| `station_network_code`, `station_code`, `station_location_code` | NET, STA, LOC |
| `station_channel` | Band code, for example `BH`. The component letter is added at read time |
| `station_latitude_deg`, `station_longitude_deg`, `station_elevation_m` | Position from `RO_station.csv` ([Station positions](#station-positions)). Empty if the converter is run without a station file |
| `station_region` | Region name. Empty if the converter is run without a station file |

### Source

| Column | Description |
|---|---|
| `source_id` | `event_index` of the event table |
| `source_origin_time` | Origin time of the adopted hypocenter, UTC |
| `source_latitude_deg`, `source_longitude_deg`, `source_depth_km` | Adopted hypocenter. Relocated depths are in km below sea level |
| `source_catalog` | Adopted solution: `hypoDD`, `ADLoc` or `bulletin` (the NIEP bulletin origin) |
| `source_magnitude`, `source_magnitude_type` | Preferred magnitude: the ROMPLUS ML, or the NIEP ML where ROMPLUS gives none. The type is `ml`. Both are empty for the 77 events with neither (456 traces) |
| `source_magnitude_author` | Catalogue of `source_magnitude`: `ROMPLUS` (216,396 traces) or `NIEP` (5,581). Empty without a magnitude (456) |
| `source_ml_romplus`, `source_mw_romplus` | ML and Mw of the ROMPLUS catalog ([Magnitudes](#magnitudes)) |
| `source_ml_niep`, `source_mw_niep` | ML of the NIEP analyst bulletin and Mw of the NIEP FDSN event service |
| `source_gap_deg` | Azimuthal gap at the adopted hypocenter |
| `source_tres_mae_s`, `source_tres_medae_s` | Mean and median of \|`TRes`\| over the event's picks that have a residual, s |
| `source_nsta`, `source_npha` | Number of distinct station codes with a pick row of the event, and number of its pick rows |
| `source_origin_time_raw` | Origin time of the NIEP bulletin, UTC |
| `source_latitude_raw_deg`, `source_longitude_raw_deg`, `source_depth_raw_km` | Hypocenter of the NIEP bulletin |

The earthquake and the noise files have one column order. The noise files add
4 columns at the end.

## Noise chunks

The chunks `noise2014` … `noise2024` (`metadatanoise{YEAR}.csv`,
`waveformsnoise{YEAR}.hdf5`) hold 89,670 noise windows. Each window is 100 s
(10,000 samples, ZNE, counts) taken from the 200 s of continuous data before the
catalog P of a RoSE event at one of its stations. Each record gave two
candidate windows. `pre100` ends 2 s before the reference P (the earlier of the
repicked and the analyst P), or at the end of the data when the record stops
earlier (68 windows). `pre200` starts at the record start, about 200 s before
the reference P. The two overlap by about 2 s.

A candidate was dropped when

1. any of four phase pickers (RED-PAN 60 s, PhaseNet+, and the original
   EQTransformer and PhaseNet weights through SeisBench 0.12.6) had a P or S
   probability peak above 0.1 inside it,
2. a catalog pick (repicked or analyst, P or S) of another event at the same
   station fell inside it or in the 60 s before it,
3. it overlapped the span from the P arrival to the end of another event's
   earthquake trace at the same station,
4. for `pre100`, a picker peak above 0.3 lay in the 30 s before it,
5. it started within 3 h (6 h for M >= 7) after a large regional earthquake
   (Aegean 2014, Amatrice and Norcia 2016, Bodrum-Kos 2017, Durres 2019, Samos
   2020, the two Kahramanmaras events and Hatay 2023), or
6. it overlapped a kept window of another event at the same station or an
   earthquake trace of another event in a different split.

All `pre100` windows that passed were kept, then
`pre200` windows in increasing order of the record score up to the size
budget: 55,830 `pre100` and 33,840 `pre200` windows. The record score is the
highest score of the P and S peaks above 0.1 that the four pickers found more
than 1 s before the end of the 200 s record, and 0 when there is no such peak.
Records with score 0 came first, in event and station order (26,855 of the
`pre200` windows). The highest kept score is 0.152.

Every window meets these rules with the released picks and traces, except in
the reference P of 12 windows (RO.SCHLR HN 10, RO.BUC EH 2). Their reference P
was taken from a pick of another station code that the pick table leaves out
([Pick table](#pick-table)), and the released picks give a reference P that
differs by 0.003 to 0.749 s.

The pickers see a 200 s record in windows. EQTransformer leaves the last 4 s
of a `pre100` window and the first 5 s of a `pre200` window unscreened,
PhaseNet the last 1.5 s and the first 2.5 s, and the other two pickers cover
them. "Noise" therefore means *no detected local arrival*, not *no
earthquake*. Weak events below the pickers' sensitivity can remain. In the
screening of the full records, the four pickers found no arrival in any
window. On the middle 60 s, the benchmark gives picks in some windows. Every window lies 2 to 200 s before a catalogued event, so the
sampling follows the seismicity, 2023 included. The station and band mix
differs from the earthquake traces (more HH, fewer BH).

The metadata columns are those of the earthquake traces, with
`trace_category = "noise"`, the label columns empty, `trace_*_in_window`
False, and `path_*` and `source_*` empty. `trace_native_sampling_rate_hz` is
filled. `split` is the split of the reference event, so a noise window of a test
event is in the test split. A window with an earthquake trace of the same event
and stream has the position, region, response status and sensitivities of that
trace. The others have those of their station and its station file. Additional
columns:

| Column | Description |
|---|---|
| `trace_window_position` | `last` (`pre100`) or `first` (`pre200`) |
| `trace_reference_event_id` | The RoSE event whose P follows the window |
| `trace_reference_p_time` | The reference P arrival (the earlier of the repicked and the analyst P), UTC |
| `trace_end_to_reference_p_s` | Seconds from the last sample to the reference P |

## Event table

`Enhanced_ROMPLUS_catalog.csv` has one row per event: 19,230 rows and 41
columns, in this order. The columns form groups: the event, the adopted
hypocenter, the magnitudes, the pick statistics at the adopted hypocenter, the
bulletin origin and its errors, the ADLoc solution and its errors, and the
hypoDD solution and its errors.

| Column | Unit | Description |
|---|---|---|
| `event_index` | | Event, `YYYY_NNNNNNN`: the year and the original ROMPLUS event id. `source_id` of the metadata, `trace_reference_event_id` of the noise metadata |
| `time`, `latitude`, `longitude`, `depth` | UTC, deg, deg, km | Adopted hypocenter (`source_origin_time`, `source_latitude_deg`, `source_longitude_deg`, `source_depth_km` of the metadata). Relocated depths are below sea level |
| `source` | | Adopted solution: `hypoDD` (15,282 events), `ADLoc` (770) or `bulletin` (3,178), the NIEP bulletin origin |
| `ML_ROMPLUS`, `Mw_ROMPLUS` | | ML and Mw of the ROMPLUS catalog ([Magnitudes](#magnitudes)) |
| `ML_NIEP`, `Mw_NIEP` | | ML of the NIEP analyst bulletin and Mw of the NIEP FDSN event service |
| `Nsta`, `Npha` | | Number of distinct station codes with a pick row of the event, and number of its pick rows (with or without a residual) |
| `gap` | deg | Azimuthal gap at the adopted hypocenter |
| `TRes_MAE`, `TRes_MedAE` | s | Mean and median of \|`TRes`\| over the event's picks with a residual, at the adopted hypocenter |
| `raw_time`, `raw_lat`, `raw_lon`, `raw_depth` | UTC, deg, deg, km | Origin of the NIEP bulletin. The depth is as the bulletin gives it |
| `raw_depth_fixed` | | 1 where the bulletin gives the depth with error 0.0 (depth fixed by the analyst), else 0 |
| `raw_time_err` | s | Bulletin: origin time error |
| `raw_smaj`, `raw_smin` | km | Bulletin: semi-major and semi-minor axes of the epicentre error ellipse |
| `raw_smaj_az` | deg | Bulletin: azimuth of the semi-major axis, clockwise from north, 0 to 180 |
| `raw_depth_err` | km | Bulletin: depth error, 0.0 where the depth was fixed (3,272 events) |
| `raw_rms` | s | Bulletin: rms of its residuals |
| `time_ADLoc`, `latitude_ADLoc`, `longitude_ADLoc`, `depth_ADLoc` | UTC, deg, deg, km | ADLoc solution with station terms, adopted or not (19,158 events) |
| `depth_at_limit_ADLoc` | | 1 where the ADLoc depth lies at a limit of its range (786 events at 0 km, 2 at 198 km), 0 for the other ADLoc solutions, empty for the 72 events without one |
| `ERH_ADLoc`, `ERZ_ADLoc`, `ERT_ADLoc` | km, km, s | Horizontal, depth and origin time standard errors of the ADLoc solution. `ERZ_ADLoc` is empty where `depth_at_limit_ADLoc` is 1 |
| `time_hypoDD`, `latitude_hypoDD`, `longitude_hypoDD`, `depth_hypoDD` | UTC, deg, deg, km | hypoDD relocation, adopted or not (15,774 events) |
| `ERH_hypoDD`, `ERZ_hypoDD`, `ERT_hypoDD` | km, km, s | Horizontal, depth and origin time errors of the hypoDD relocation, as one standard error |

The events were located with ADLoc and station terms (19,158 solutions) and
relocated with hypoDD (15,774 solutions), on travel-time tables of the 1D model of Koulakov et al. (2010,
Table 2). [`relocation/README.md`](../relocation/README.md) gives the rule
that chose the adopted solution. The 15,774 hypoDD solutions include the 492
crustal results that the release replaced by the bulletin origin. `Nsta`,
`Npha`, `gap`, `TRes_MAE` and `TRes_MedAE` are computed from the released
picks of the event at the adopted hypocenter. The 21 events whose RO.SCHL..HH
picks the pick table leaves out ([Pick table](#pick-table)) were located with
those picks.

Each solution keeps its own errors, since each method estimates them
differently:

* hypoDD: the errors of its LSQR solution, divided by 2.7955 because hypoDD
  writes them at the 95 % confidence level. `ERH_hypoDD` is the mean of the
  east and north errors. hypoDD computes the origin time error but does not
  write it. `relocation/20_hypodd_time_errors.sh` adds it to the output. LSQR
  errors are known to be too small (Waldhauser, 2001).
* ADLoc gives no error. `ERH_ADLoc`, `ERZ_ADLoc` and `ERT_ADLoc` are the
  standard errors of the linearized problem at the ADLoc solution, from the
  picks ADLoc used (within its 1.5 s residual limit) with the station terms
  (`relocation/21_location_errors.py`). `ERH_ADLoc` is the mean of the east and
  north standard errors. They are not capped: a solution that the release did
  not adopt can have a very large error (largest 216 km horizontal, 737 km
  vertical).
* The bulletin errors (`raw_time_err` to `raw_rms`) are the values that the
  NIEP bulletin gives, copied as text. The bulletin does not state their
  confidence level. The five error columns `raw_time_err` to `raw_depth_err`
  are empty for the five events where the bulletin writes `-1` (2016_0000404, 2016_0000531, 2016_0000605, 2016_0000719,
  2016_0000809). `raw_rms` is the bulletin's own and not comparable with
  `TRes_MAE`, which is computed over the release picks at the adopted
  hypocenter.

The error of the adopted hypocenter is `ER*_hypoDD` where `source` is
`hypoDD`, `ER*_ADLoc` where it is `ADLoc`, and the bulletin errors
`raw_time_err` to `raw_depth_err` where it is `bulletin`.
Neither method's errors include the error of the velocity model.

### Magnitudes

| Column | Meaning |
|---|---|
| `ML_ROMPLUS`, `Mw_ROMPLUS` | ML and Mw of the ROMPLUS file `romplus.txt` published by NIEP, updated 2026-08-24 (18,295 of 19,230 events) |
| `ML_NIEP` | ML of the NIEP analyst bulletin (19,076 events) |
| `Mw_NIEP` | Mw of the NIEP FDSN event service (118 events from 2017 to 2020, all with ROMPLUS values) |

A ROMPLUS row is given to the event with the same bulletin origin time (to
0.01 s) and epicentre (17,918 events). An event left over takes the closest
unused row within 5 s and 0.3 degrees (377 events). No row is given to two
events. In 43 of the 45 pairs of events that are one earthquake entered twice,
only one event has ROMPLUS magnitudes
([Earthquakes entered twice](#earthquakes-entered-twice)).

The preferred magnitude `source_magnitude` of the metadata is the ROMPLUS ML,
or the NIEP ML for the 858 events that ROMPLUS does not list.
`source_magnitude_author` names the bulletin. 77 events have no magnitude.

The NIEP ML equals the ROMPLUS ML in 17,224 of the 18,218 events that have
both, and differs by more than 0.1 in 91. The two Mw columns differ: in the 118
events with both, NIEP Mw and ROMPLUS Mw differ by 0.48 in the median and by
up to 1.44. ROMPLUS gives the same value for ML and Mw in 962 events, so
`Mw_ROMPLUS` is not an independent moment magnitude.

## Pick table

`Enhanced_ROMPLUS_picks.csv` has one row per event, stream and phase: 429,913
rows, 259,897 with the analyst time and 170,016 repicked times (RED-PAN-60s times, of which 23,700
P times were replaced by the time of the AIC minimum).
Columns in file order:

| Column | Unit | Description |
|---|---|---|
| `event_index` | | Event, as in the event table |
| `station_id` | | Stream `NET.STA.LOC.BAND` the pick was made on. The dataset has a trace of the pick only where the metadata list that event and stream (`station_network_code`, `station_code`, `station_location_code`, `station_channel`) |
| `station` | | Station code of the pick, the STA of `station_id` |
| `phase_hint` | | `p` or `s`. The bulletin names each arrival P or S without a branch name (Pg, Pn, Sg, Sn), so a label marks the P or S arrival whether the wave traveled within the crust or was refracted below the Moho |
| `final_arrival` | UTC | Released arrival, the label time (`trace_{p,s}_arrival_time` of the metadata) |
| `pick_source` | | `manual` or `repick` (`trace_{p,s}_status` of the metadata) |
| `repick_method` | | `aic` for the 23,700 repicked P times that are the time of the AIC minimum on the vertical component, `redpan` for the other 146,313 repicked times, empty for the analyst times and for 3 repicked P times whose method is not recorded |
| `manual_arrival` | UTC | Analyst arrival time (NIEP bulletin) |
| `theo_arrival` | UTC | Origin time plus the travel time from the adopted hypocenter on the tables of the 1D relocation model, without station terms. Empty where `TRes` is empty |
| `TRes` | s | `final_arrival - theo_arrival`. Empty at stations outside the relocation |
| `station_term` | s | ADLoc station term of the site and phase, estimated with the ADLoc locations. `TRes - station_term` is the residual at the adopted hypocenter corrected by this term |
| `back_azimuth` | deg | Station to source azimuth, 0 to 360, at the adopted hypocenter, 3 decimals (`path_back_azimuth_deg`) |
| `epi_dist`, `hyp_dist` | km | Epicentral and hypocentral distance at the adopted hypocenter, 3 decimals. `hyp_dist` uses the depth plus the station elevation (`path_ep_distance_km`, `path_hyp_distance_km`) |

The repicks were made with the RED-PAN-60s checkpoint `REDPAN_60s_240107`,
searched within 3 s (P) and 5 s (S) of the analyst time, or, without an
analyst time, of the theoretical time of an earlier location (NonLinLoc, 3D
model). `final_arrival` is the repick when it has a higher SNR than the analyst
time, or, without an analyst time, when it lies within 3 s (P) or 5 s (S) of
that theoretical time. Otherwise it is the analyst time. A repick more than
3 s (P) or 5 s (S) from the analyst time is never used. A theoretical time is
never a label.

The SNR compared in this choice is the RMS amplitude of the 5 s after the time
over that of the 5 s before, the largest of the three components, after a 1 Hz
high-pass filter and a 5 % taper of the RED-PAN input slice. The slice starts
5 s before the analyst P (10 s before the theoretical P without one), so the
noise window of most P times lies in the tapered start of the slice. For an
`aic` time the ratio comes from 1 s windows on the vertical component of a 10 s
slice, and the RED-PAN time was replaced when the AIC time had the higher
ratio. The RED-PAN input slice is not part of the release, so these ratios
cannot be recomputed from the released traces. Select data on
`trace_p_snr_db` and `trace_s_snr_db` instead.

The table leaves out:

* Picks of one station code made on the record of another station (TIR on
  GE.TIRR, BUC and BUC1 on each other's streams, SCHL on RO.SCHLR). Every row
  has the station code of its stream, and no trace has a component file that
  holds another station's record.
* Both phases of the 29 streams whose final S would lie at or before the final
  P.
* The picks of the 21 RO.SCHL..HH records of 2022 whose Z file holds the record
  of RO.SCHLR, 3.4 km away (42 rows).

## Station files and responses

`rose_stationxml.zip` holds 226 station files, `rose_stationxml/<NET>/<STA>.xml`.
II.KIV and IU.ANTO have picks only and no file.

* 193 files are the operator's export at channel level. Their response stages
  come from other StationXML of the same channels (same codes, sample rate,
  sensitivity and input unit, and the same epoch or, for 153 epochs, a longer
  one that holds it).
* 17 files come from the operators' FDSN station services. They are the
  stations where 52 traces of the release, compared with the operators'
  waveforms of the same times, hold the operators' own counts: CZ.VRAC,
  GE.TIRR, HU.AMBH, HU.BSZH, HU.LTVH, HU.MORH, HU.TRPA, KO.BCA, KO.BZK,
  KO.CTYL, KO.EZN, KO.KDZE, KO.KLYT, KO.KTUT, KO.PHSR, KO.SILT and MN.BLY
  (7,864 rows).
* 16 files come from the version 5 archive, converted from a SeisComP
  inventory. At these stations a row has a sensitivity only where that file
  and the operator's station file agree within 0.1 % on all three components
  (358 rows of CZ.MORC, GE.APE, GE.PSZ, MN.VTS, SJ.FRGS and SJ.GRUS).

Every sensitivity in the metadata equals the sensitivity of the channel epoch
of its station file at the start time of the component. The metadata give a
sensitivity for all three components of 216,029 earthquake traces, for the
vertical only of 144, and for none of 6,260 (`missing_response`). Of the noise
windows, 87,812 have all three and 1,858 none. 648,231 earthquake components
have a sensitivity, and 639,300 of them (98.6 %) lie on a channel epoch with
response stages. For the noise windows these numbers are 263,436 and 260,205
(98.8 %). 22 streams at 20 RO stations have the sensitivity only.

Exceptions:

* At the sensitivity frequency the stages of RO.TLCR EH give 1.0104 times the
  stated sensitivity, and those of HU.MORH and HU.TRPA BH 1.0117 times.
* At RO.NEHR HH the station file and the metadata have the sensitivity and
  stages of the operator's earlier inventories (884663000.0), which the
  amplitudes agree with, not the export's 7077310000.0.
* RO.BURAR BH has no instrument response in any channel epoch, and all its
  traces and noise windows are `missing_response`. The channel epochs from
  2002-08-08 to 2017-10-05 (KS-54000) describe a response in M/S**2 whose
  stages, relative to the sensitivity at 5 Hz, are 0.06 at 1 Hz and 0.23 at
  2 Hz. In velocity this response rises about 87 times from 1 to 5 Hz, so it is
  flat in neither velocity nor acceleration. Amplitudes converted with the
  sensitivity are about ten times below those of the other stations, and
  amplitudes converted with the full response differ from them by a factor of
  about 25. From 2017-10-05 the response of the new sensor gave amplitudes
  several times low. The station file keeps the
  channel epochs and their sensor description without a response
  (`relocation/26_burar_response.py`).
* At the 33 stations whose file comes from the operators or the version 5
  archive, 1,331 rows are `missing_response`: SJ.BOVS and eight TU stations
  (878, no operator file), SJ.DJES (435, other or no values in the operator's
  file and no operator waveforms to compare), and 18 rows where the operator's
  file has no entry for the time.

### Station positions

The station positions of the metadata come from the station list used to build the
dataset, `RO_station.csv`, which is not part of the data record. At 13
stations they differ from every StationXML epoch by more than 0.001 degree or
10 m, mostly because the provider files give the elevation about ten times too
large (for example RO.MFTR: 980 m in the StationXML, 41 m in `RO_station.csv`).
The metadata keep the `RO_station.csv` values.

### Channel epoch list

`rose_channel_epochs.csv` has one row for each of the 1,600 channel epochs of
the station files that hold the start of an earthquake trace or noise window
(225 stations: the station file of RO.CBBR has no EH channel for its two EH traces).

| Column | Description |
|---|---|
| `network`, `station`, `location`, `channel` | Codes of the channel, as in the station file. `channel` has the component letter. `location` is empty in every row |
| `start_time`, `end_time` | Start and end of the channel epoch, UTC. `end_time` is empty for an open epoch |
| `sample_rate_hz`, `sensor` | Sample rate (Hz) and sensor description of the station file. The rate is that of the station metadata: on 12 streams the raw records have another rate ([Sampling rates](#sampling-rates)) |
| `input_unit`, `sensitivity`, `sensitivity_frequency_hz` | Input unit (`M/S` or `M/S**2`), instrument sensitivity (counts per input unit) and its frequency. Empty where the file gives none |
| `response` | `stages` (response stages present, 1,522 epochs), `sensitivity_only` (69) or `none` (9) |
| `stages_from` | Where the stages come from, and whether from the same epoch or a longer one that holds it |
| `stages_over_sensitivity` | Response of the stages at the sensitivity frequency, divided by the sensitivity |
| `earthquake_components`, `earthquake_components_without_sensitivity` | Components of earthquake traces on this epoch with a sensitivity in the metadata, and without one |
| `noise_components`, `noise_components_without_sensitivity` | The same for the noise windows |
| `flag` | See below |

| `flag` | Channel epochs | Meaning |
|---|---|---|
| `ok` | 1,471 | The metadata use the sensitivity, and the response stages are present |
| `sensitivity_only` | 69 | The metadata use the sensitivity. No source gives response stages (22 streams at 20 RO stations) |
| `not_used` | 36 | The station file has a sensitivity, the metadata give none |
| `stage_gain_differs` | 9 | The stages give more than 1 % more or less than the sensitivity (RO.TLCR, HU.MORH, HU.TRPA) |
| `response_removed` | 9 | RO.BURAR BH: the response is left out of the station file |
| `partly_used` | 3 | The metadata give no sensitivity for some rows of the epoch (MN.VTS) |
| `sensitivity_replaced` | 3 | RO.NEHR HH: sensitivity and stages of the operator's earlier inventories |

## Trace flag list

`rose_trace_flags.csv` lists the traces and noise windows with a faulty
component: 11,960 rows for 11,698 of the 312,103 traces and noise windows
(1,384 earthquake traces and 318 noise windows of the test split). A trace with
two flags has two rows. Join it to the metadata on `trace_name_original`. The
flags are computed from the released waveforms (100 samples per second,
counts).

| Column | Description |
|---|---|
| `trace_name_original` | Name of the trace or noise window, as in the metadata |
| `trace_chunk`, `trace_category`, `split` | As in the metadata |
| `station_network_code`, `station_code`, `station_location_code`, `station_channel` | Stream of the trace, as in the metadata |
| `flag` | See below |
| `components` | Letters Z, N, E separated by commas: the components with the fault. For `near_dead` the low components (the fault can be in another one). For `duplicate` each item is a pair (`ZN`, `ZE`, `NE`) |
| `note` | The measured values behind the flag |

| `flag` | Rows | Definition |
|---|---|---|
| `constant` | 3,768 | A component with one value over the whole trace (mostly RO.LELR HH N in 2023 and 2024, and BS.BLKB HH Z) |
| `duplicate` | 1,440 | Two components, neither constant, whose first differences have a correlation coefficient of 0.99 or more in size and a rank correlation coefficient of 0.5 or more in size. A negative coefficient is an inverted copy. Nearly always Z and N |
| `near_dead` | 6,596 | A component, not constant, whose median absolute first difference is below 10 % of the larger median of the other two components, and whose mean absolute first difference is below 10 % of their larger mean |
| `flat_5s` | 153 | A component, not constant, with 500 or more identical samples in a row (5 s) |
| `huge_value` | 3 | A component with a value above 2**31 in size |

Both measures of `duplicate` and `near_dead` vary without a gap, so each
threshold is a choice, and a trace just outside one is not listed. `note`
gives the measured values for a stricter or looser cut. `near_dead` marks the
trace, not the faulty component: use the list to leave out whole traces. The
list is not a full quality check.

## Chunks and splits

`RoSE(path)` reads the chunk names from the `chunks` file (or, without that
file, from the file names) and joins the chunks into one dataset. It loads the
earthquake chunks `{YEAR}` and `{YEAR}b`. SeisBench sorts chunk names, so chunk
`{YEAR}b` follows chunk `{YEAR}`. `RoSE(path, include_noise=True)` loads both
classes, and `RoSE(path, chunks=[f"noise{y}" for y in range(2014, 2025)])` the
noise alone. Select a class on `trace_category`. A plain
`seisbench.data.WaveformDataset` loads every chunk. To keep the noise out, pass
it `chunks=[f"{y}{b}" for y in range(2014, 2025) for b in ("", "b")]`. To
restrict to some years:

```python
data = RoSE(path)
data.filter(data.metadata["trace_chunk"].astype(str).str[:4].isin(["2018", "2019", "2020"]),
            inplace=True)
```

The `split` column is `train`, `dev` or `test`, set per event by
`rose.splits.hash_split` (salt `ROMPLUS-singleEQ-v1`). All traces of one event
share a split, and a noise window has the split of its reference event.
SeisBench's `WaveformDataset.dev()` and `RoSE.dev()` read `dev`. 45 pairs of
events are one earthquake entered twice, and 23 of these pairs are in
different splits ([Earthquakes entered twice](#earthquakes-entered-twice)).
For another split, overwrite the column, for example by year:

```python
year = data.metadata["trace_chunk"].astype(str).str.extract(r"(\d{4})")[0]   # "2023" for 2023, 2023b and noise2023
data.metadata["split"] = "train"                            # replaces the published split
data.metadata.loc[year == "2023", "split"] = "dev"
data.metadata.loc[year == "2024", "split"] = "test"
```

## Known issues in the earthquake traces

### P times at the first sample of a trace

703 P times with `trace_p_status` = `repick` lie within 0.2 s of the first
sample of their trace and are not P arrivals. These traces start 31 to 50 s
after the origin time at epicentral distances of 196 to 321 km, which is about
the time of the P arrival, and the event waveform files hold no samples before
this time. Where the analyst P pick was missing, the waveform given to RED-PAN
started 10 s before the theoretical P time, and the part before the first
recorded sample was filled with the median of the component. RED-PAN placed
the P time at the step where the filled part meets the recording. For 3 of
the 703 the method of the repick is not recorded (`trace_p_repick_method` is
empty). No other RED-PAN P time lies within 1 s after the first sample of a
trace.

The release keeps the 703 times, and users should leave them out. Of them, 665
lie before the trace (`trace_p_in_window` False; train 477, dev 83, test 105)
and 38 are P labels inside it (train 29, dev 7, test 2). The benchmark does not
score a label before its trace, so it leaves out the 105 and scores the 2. In
the trace metadata the 703 are exactly the P times with the status `repick`
whose sample index is below 20 or empty:

```python
m = data.metadata
first_sample = (m["trace_p_status"] == "repick") & ~(m["trace_p_arrival_sample"] >= 20)   # 703 traces
```

Their `trace_p_snr_db` is empty, so a selection that keeps only the P labels
with an SNR value also leaves them out, together with the other P labels
without a value. The pick table has no SNR column. Their rows there are the P
rows with `pick_source` = `repick` and the `event_index` and `station_id` of
these traces (`source_id` and the stream of the trace).

### Traces without a P label

19,230 earthquake traces (train 13,591, dev 2,822, test 2,817) have no P
label, and their `trace_p_status` is empty. The analyst picked only S for
their stream, and the repicking added no P time. Their waveform starts 30 s
before the analyst S time (29.9 to 30.1 s for 99.4 % of them), so the time of
the P arrival lies inside most of these traces, without a label. The theoretical P time, computed
as for `trace_p_theoretical_time` (which is empty for these traces), lies
inside 18,925 of them, 6,127 of these in the first 10 s, and before the first
sample of 305. Whether the P arrival is visible was not checked. A selection
for training or testing P picking should leave them out:

```python
data = RoSE(path)
data.filter(data.metadata["trace_p_status"].notna(), inplace=True)   # leaves out 19,230 traces
```

Their S labels can be used for S picking. The RoSE benchmark of this toolkit
counts false picks on the noise windows only
([`phase_picking/results/README.md`](../phase_picking/results/README.md)), so
a P pick on one of these traces counts neither as a true nor as a false
positive there.

### Late RED-PAN S labels at seven streams

At 7 of the 112 streams with 100 or more RED-PAN S times that replaced or added
an S label, the median RED-PAN minus analyst S time exceeds 1 s: RO.GRER..EH
2.44 s, RO.ODBI..BH 1.84 s, RO.ISR..BH 1.80 s, RO.ODBI..EH 1.18 s, RO.MLR..HH
1.15 s, RO.BISRR..HH 1.14 s and RO.BURAR..BH 1.02 s. P at these streams is not
late (median −0.09 to +0.02 s), so the delay is not a clock error. These
RED-PAN S times fit the released hypocenters worse than the analyst S times
kept at the same streams: the median residual minus station term is +0.89 s
against −0.18 s. They are 4,124 released S labels (train 2,910, dev 592, test
622). The release keeps them unchanged, and the analyst time stays in
`manual_arrival` of the pick table where one exists. Select them by stream
(`station_network_code`, `station_code`, `station_location_code`,
`station_channel`) and `trace_s_status` = `repick`. A selection by station alone
also takes the other bands of these stations (6,895 labels).

### Earthquakes entered twice

45 pairs of events (90 events, 894 traces) are one earthquake listed twice in
the NIEP bulletin. In each pair the two events have released arrivals within
1 s at two or more of the same station phases, and their traces on the 297
station streams they share overlap by at least 82 %. In 35 pairs the analyst
picks are the same. In the other 10 the analyst picks of one event are shifted
by a median of 0.7 to 4.8 s, but the released arrivals of the two events still
agree within 1 s at two or more station phases. The relocated origin times of
the two events differ by less than 5 s in every pair. Because the split is set
by event, 23 pairs are in different splits: 13 train and dev, 8 train and test,
and 2 dev and test. They share 181 pairs of traces across splits, of which 71
are test traces (0.2 % of the 32,821 test traces). In 43 pairs only one event
has ROMPLUS magnitudes. The published benchmark uses the splits as released.
Users who need strictly separate splits can drop one event of each pair or move
both events into one split.

| Event A | Event B | Analyst picks | Splits | Shared streams |
|---|---|---|---|---|
| `2014_0001272` | `2014_0001273` | shifted 2.5 s | **test / train** | 9 |
| `2015_0000224` | `2015_0000335` | shifted 2.9 s | **train / dev** | 5 |
| `2015_0001304` | `2015_0001305` | shifted 4.8 s | train | 6 |
| `2015_0001550` | `2015_0001551` | same | train | 14 |
| `2015_0001692` | `2015_0001693` | same | **test / train** | 4 |
| `2016_0000020` | `2016_0000021` | same | train | 3 |
| `2016_0000041` | `2016_0000042` | same | train | 3 |
| `2016_0000055` | `2016_0000056` | same | **train / dev** | 15 |
| `2016_0000404` | `2016_0000405` | same | train | 6 |
| `2016_0000422` | `2016_0000423` | same | train | 6 |
| `2016_0000531` | `2016_0000532` | same | **train / dev** | 9 |
| `2016_0000687` | `2016_0000688` | same | **dev / train** | 17 |
| `2016_0000719` | `2016_0000720` | same | **test / train** | 12 |
| `2016_0000809` | `2016_0000810` | same | **train / dev** | 17 |
| `2016_0000931` | `2016_0000932` | shifted 1.2 s | train | 3 |
| `2016_0001090` | `2016_0001091` | same | **train / dev** | 4 |
| `2016_0001115` | `2016_0001116` | same | train | 4 |
| `2016_0001134` | `2016_0001135` | same | **train / dev** | 3 |
| `2016_0001142` | `2016_0001143` | same | train | 2 |
| `2016_0001150` | `2016_0001151` | same | train | 5 |
| `2016_0001290` | `2016_0001291` | shifted 0.7 s | train | 2 |
| `2016_0001310` | `2016_0001311` | same | **train / test** | 5 |
| `2016_0001328` | `2016_0001331` | same | train | 2 |
| `2016_0001372` | `2016_0001373` | same | **dev / test** | 5 |
| `2016_0001383` | `2016_0001384` | same | **dev / test** | 7 |
| `2016_0001602` | `2016_0001603` | same | **train / dev** | 4 |
| `2016_0001604` | `2016_0001605` | same | train | 3 |
| `2016_0001725` | `2016_0001726` | same | train | 6 |
| `2017_0000295` | `2017_0000296` | shifted 2.9 s | **train / dev** | 4 |
| `2017_0000679` | `2017_0000681` | same | train | 4 |
| `2017_0000694` | `2017_0000695` | same | train | 7 |
| `2017_0000704` | `2017_0000705` | same | **dev / train** | 10 |
| `2017_0000744` | `2017_0000745` | shifted 1.5 s | **train / test** | 5 |
| `2017_0001159` | `2017_0001160` | same | train | 5 |
| `2017_0001180` | `2017_0001191` | shifted 1.0 s | train | 8 |
| `2017_0001202` | `2017_0001213` | shifted 0.8 s | **train / test** | 7 |
| `2017_0001224` | `2017_0001235` | shifted 1.1 s | train | 5 |
| `2017_0001305` | `2017_0001306` | same | train | 12 |
| `2018_0000219` | `2018_0000220` | same | **train / test** | 12 |
| `2018_0000716` | `2018_0000718` | same | **train / test** | 5 |
| `2018_0000866` | `2018_0000867` | same | train | 5 |
| `2018_0001025` | `2018_0001026` | same | **train / dev** | 7 |
| `2020_0000683` | `2020_0000684` | same | **dev / train** | 6 |
| `2020_0000875` | `2020_0000878` | same | train | 5 |
| `2023_0004052` | `2023_0004053` | same | **train / dev** | 9 |

"Analyst picks" is `same` when the median shift of the analyst picks between
the two events is at most 0.5 s, and gives that median otherwise. "Shared
streams" counts the station streams with a trace of both events (297 in all).

Distinct earthquakes close in time also share records. 1,748 of the 32,821
test traces (5.3 %) overlap in time a train or dev trace of another event on
the same stream. No noise window overlaps an earthquake trace of another split.

### Sampling rates

The released waveforms follow the rate of the raw record
(`trace_native_sampling_rate_hz`). Interpolation between 20 Hz samples onto the
100 Hz axis leaves two of every five fourth differences of the released samples
at zero. This pattern appears in 3,999 of 4,000 random traces exactly where the
raw header gives 20 Hz. A trace recorded at 20 Hz has no recorded signal above
10 Hz, only images of the interpolation. Records at 200 Hz were brought to
100 Hz by keeping every second sample, without a low-pass filter: in 40 traces
and noise windows sampled over the seven 200 Hz streams, the released samples
equal every second raw sample up to float32 rounding. Energy between 50 and
100 Hz is therefore folded below 50 Hz in the 1,737 earthquake traces and 1,281
noise windows recorded at 200 Hz.

The channel epochs of `rose_channel_epochs.csv` give another rate for 2,310 of
the earthquake traces and 1,589 of the noise windows, on 12 streams. For
example RO.CPSR and RO.VASR HH have 100 Hz where the records are at 200 Hz,
SJ.BOVS and SJ.DJES BH 20 Hz where they are at 50 Hz, and RO.MLR BH 40 Hz
where they are at 20 Hz. `sample_rate_hz` there is the rate of the station
metadata, not of the record. On the five streams above whose rates are 20, 40
or 50 Hz, the interpolation pattern follows the raw header, not the channel
epochs.

### Gaps and faulty components

Gaps in the raw records were filled by interpolation when the SAC files were
made, and the fill is not recorded. Padding of 5 s or more and dead components
are in `rose_trace_flags.csv` ([Trace flag list](#trace-flag-list)).

### One wrong sample at the end of 3,067 BH traces (data versions 1 to 3)

In data versions 1 to 3, one or more components of 3,067 earthquake traces
(1.4 %) have one wrong sample at their end: infinite (928 traces) or finite
with a step from the previous sample 10 to more than 1,000 times the largest
step elsewhere in the trace (train 2,139, val 451, test 477).
All are BH traces recorded at 20 or 50 Hz. The build resampled them with
ObsPy's `Trace.interpolate(100)`, whose default method reads one value past
the end of its input arrays when rounding puts the last output time just after
the last input sample. In a few traces the wrong sample is the last one before
median padding. Version 4 replaces the wrong sample with the sample before it
in 3,537 BH traces (6,773 samples in 6,771 components): the 3,067 traces and
470 with a milder case. Later versions need no repair. For versions 1 to 3,
apply this function to the output of `dataset.get_waveforms(i)`:

```python
import numpy as np


def repair_trace_end(x, factor=10.0):
    """Repair the end-sample defect of RoSE data versions 1 to 3 in one (3, npts) trace."""
    x = np.array(x, dtype=np.float64)
    for c in x:
        n = len(c)
        r = n - 1
        while r > 0 and c[r - 1] == c[n - 1]:
            r -= 1  # c[r:] is the constant run at the end
        cand = sorted({i for i in (r - 1, n - 2, n - 1) if i >= 1})
        body = c[:cand[0]]
        body = body[np.isfinite(body)]
        lim = factor * (np.max(np.abs(np.diff(body))) if body.size > 1 else 0.0)
        for i in cand:
            if not np.isfinite(c[i]) or abs(c[i] - c[i - 1]) > lim:
                c[i] = c[i - 1]
    return x
```

or register it as the first augmentation of a SeisBench generator, before any
window is cut:

```python
@generator.augmentation
def repair(state_dict):
    x, meta = state_dict["X"]
    state_dict["X"] = (repair_trace_end(x).astype(x.dtype), meta)
```

## Changes between versions

[`ZENODO.md`](ZENODO.md#data-record-versions) lists the DOI and the changed
files of each version.

| Version | Changes |
|---|---|
| 1 | Earthquake chunks `2014` … `2024`, event table, pick table and station files. A missing label sample is `-1`, which SeisBench labellers read as an onset at sample 0 |
| 2 | Adds the noise chunks. A missing label sample is empty, and every time has fractional seconds. Its noise metadata do not match its noise waveforms, so do not use its noise chunks |
| 3 | Replaces the noise metadata and two noise waveform files so that they match (89,693 noise windows) |
| 4 | Repairs the end sample of 3,537 BH traces ([above](#one-wrong-sample-at-the-end-of-3067-bh-traces-data-versions-1-to-3)) and recomputes the Mw and ML measured for this dataset |
| 5 | Drops the measured magnitudes and gives the bulletin magnitudes instead (`ML_ROMPLUS`, `Mw_ROMPLUS`, `ML_NIEP`, `Mw_NIEP`) |
| 6 | New pick table and relocated hypocenters, with the labels and hypocenter columns taken from them. Adds 3,234 traces (chunks `{YEAR}b`), station files with response stages, `rose_channel_epochs.csv` and `rose_trace_flags.csv` |
| 7 | Adds the location and origin time errors of the adopted hypoDD and ADLoc solutions to the event table |
| 8 | Changes the columns of every table (below). Waveforms, label times, label samples, splits and hypocenters are those of version 7 |

**Versions 1 to 5.** `source_catalog` and `source` are `hypoDD_3D`, `SSST` or
`ROMPLUS`. The theoretical times come from NonLinLoc. `Nsta` and `Npha` are the
stations and phases used by that relocation. A label could be the pick of
another station code on the same stream (102 labels on 62 traces).

**Versions 2 to 4** have the measured magnitudes `Mw`, `Mw_sigma`, `Mw_quality`,
`Mw_nstations`, `Mw_fc_Hz`, `ML`, `ML_nstations` and `ML_warning` in the event
table, `Mw` and `ML` in the pick table, and `source_mw`, `source_mw_sigma`,
`source_mw_quality`, `source_mw_nstations`, `source_mw_fc_hz`, `source_ml`,
`source_ml_nstations`, `source_ml_warning` and `source_magnitude_uncertainty`
in the metadata. Their integer fields are
`-1` when the event has no magnitude on that scale, also in the noise rows.
`source_magnitude_type` is `mw` where a moment magnitude was measured,
otherwise `ml`, and empty if neither. The magnitudes of version 4 are computed
from the repaired waveforms.

**Version 5.** `source_magnitude` is the ROMPLUS ML, or the NIEP ML where
ROMPLUS gives none. `rose_stationxml.zip` no longer has
`_merged_for_sourcespec.xml`. The noise windows of versions 3 to 5 include two IU.ANTO windows,
whose horizontal channels BH1 and BH2 (196° and 286°) are stored as E and N.
In 29 of their noise windows `trace_status_physical` differs from the
earthquake traces of the same station and band, and `station_region` is empty
in 345.

**Version 6.** `source_catalog` and `source` are `hypoDD`, `ADLoc` or
`ROMPLUS`. New columns: `station_term` (pick table) and `raw_depth_fixed`
(event table). Every `trace_name_original` has the form
`{source_id}_{NET.STA.LOC.BAND}`. The row index of a version 5 trace shifts.
Join version 5 and version 6 rows on `trace_name_original`. 73 version 5 traces are not in version 6 (train 52, val
10, test 11): 17 have no label once the streams with an S at or before the P
are left out, 35 have no pick of their own station code (RO.SCHLR..HN 33,
GE.TIRR..BH 2), and 21 are the RO.SCHL..HH records whose Z file holds another
station. 23 version 5 noise windows are not in version 6 (train 19, val 3,
test 1): 21 do not meet the selection rules with the version 6 picks and
traces, and 2 are the IU.ANTO windows. Their samples remain in the HDF5 files,
and no metadata row points to them.

**Version 7.** Adds `ERH_hypoDD`, `ERZ_hypoDD`, `ERT_hypoDD` (filled for the
15,282 events with `source` `hypoDD`) and `ERH_ADLoc`, `ERZ_ADLoc`,
`ERT_ADLoc` (the 770 events with `source` `ADLoc`) after `Mw_NIEP`.

**Version 8.** The 33 HDF5 files and `chunks` are those of version 7.
`relocation/25_release_tables.py` rewrites the 37 tables with the headers of
`rose/schema.py`, and `relocation/26_burar_response.py` removes the RO.BURAR BH
response. Every file keeps its rows and their order.

| File | Version 7 name | Version 8 name |
|---|---|---|
| `Enhanced_ROMPLUS_catalog.csv` | `TRes_MAD` | `TRes_MedAE` |
| `rose_channel_epochs.csv` | `sample_rate` | `sample_rate_hz` |
| `metadata*.csv` | `source_tres_mad_s` | `source_tres_medae_s` |

`TRes_MAD` and `source_tres_mad_s` hold the median of \|`TRes`\|, not a median
absolute deviation.

* Added: `depth_at_limit_ADLoc` (event table), `repick_method` (pick table),
  `trace_native_sampling_rate_hz`, `trace_p_repick_method` and
  `source_magnitude_author` (metadata).
* Dropped: `trace_completeness` (`ok` in every row), and in the noise metadata
  `trace_screen_rule` and `trace_screen_pick_threshold` (the same rule and
  `0.1` in every row, see [Noise chunks](#noise-chunks)). Also dropped are the
  columns computed on data that the release does not contain: `final_snr` of
  the pick table (the ratio compared in the choice of the label time, see
  [Pick table](#pick-table)), and the record score
  `trace_screen_record_max_score` and the eight per picker maxima
  `trace_screen_max_{p,s}_{redpan_60s,phasenetplus,eqtransformer,phasenet}` of
  the noise metadata, computed over the 200 s record of which the window is
  100 s.
* `trace_p_snr_db` and `trace_s_snr_db` are recomputed in dB
  ([Label SNR](#label-snr)). In versions 1 to 7 they hold `final_snr`, a
  linear ratio despite the name: a threshold of 5 there is about 14 dB.
* The value `ROMPLUS` of `source` (3,178 events) and `source_catalog` (27,881
  traces) is now `bulletin`. These hypocenters are the origins of the NIEP
  bulletin, and 75 of these events have no ROMPLUS row. `ROMPLUS` now names
  only the catalogue of `ML_ROMPLUS` and `Mw_ROMPLUS`.
* `split`: `val` is now `dev` (32,356 traces, 13,149 noise windows, 1,761 rows
  of `rose_trace_flags.csv`).
* The event table has every hypoDD and ADLoc solution with its own errors. In
  version 7 the six `ER*` columns were filled only for the adopted solution.
  The bulletin errors `raw_time_err` to `raw_rms` are new.
* Times end without `Z`, and `source_origin_time` has a `T` in place of a
  space. A trailing `Z` made SeisBench read the earthquake times as zone aware
  and the empty noise times as naive, so that `source_origin_time` of a dataset
  with both classes was no datetime column.
* `-1` is now empty in `source_nsta` and `source_npha` of the noise rows.
* `back_azimuth`, `epi_dist`, `hyp_dist` of the pick table and `path_*` of the
  metadata are rounded to 3 decimals (0.001 degree, 1 m).
* RO.BURAR BH has no response in any channel epoch
  ([Station files and responses](#station-files-and-responses)). In version 7
  the channel epochs before 2017-10-05 had one.

The toolkit reads versions 1 to 8. `RoSE.dev()` and `RoSE.train_dev_test()`
take `val` and `dev` alike, and `rose.convert` reads `TRes_MedAE` or
`TRes_MAD`. SeisBench's own `WaveformDataset.dev()` finds no trace in versions
1 to 7. The `chunks` file of versions 2 to 8 lists the noise chunks, and from
version 6 also the chunks `{YEAR}b`. Toolkit versions before v0.4.0 load every
chunk in that file. Pass them
`chunks=[f"{y}{b}" for y in range(2014, 2025) for b in ("", "b")]` (versions 6
to 8) or `chunks=[str(y) for y in range(2014, 2025)]` (versions 1 to 5) to keep
the noise out.
