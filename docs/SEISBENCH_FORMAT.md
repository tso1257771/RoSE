# RoSE in SeisBench format

Reference for the dataset directory produced by
`rose.convert.convert_all`, e.g.

```
data/rose/
    chunks                 text file, one chunk name per line
    metadata2014.csv       SeisBench metadata for chunk "2014"
    waveforms2014.hdf5     HDF5 with bucketed waveform arrays
    metadata2014b.csv      version 6: traces added in chunk "2014b"
    waveforms2014b.hdf5
    metadata2015.csv
    waveforms2015.hdf5
    ...
    metadatanoise2014.csv  noise windows of chunk "noise2014" (version 2 on)
    waveformsnoise2014.hdf5
    ...
```

## Waveforms HDF5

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

Each row in `metadata{YEAR}.csv` carries `trace_name = "bucket{i}$row,:3,:N"`,
which SeisBench uses to slice the right window out of the bucket array. A trace
alone in its bucket (14 traces in version 6) is stored as its own dataset, and
its `trace_name` is that dataset's name, `{source_id}_{NET.STA.LOC.BAND}`. The
same `trace_name` occurs in several chunks; `trace_chunk` and `trace_name`
together address one waveform, and `trace_name_original` names one trace.

## Metadata columns

### Trace
| Column | Description |
|---|---|
| `trace_name` | SeisBench bucket address (auto) |
| `trace_name_original` | `{event_index}_{NET.STA.LOC.BAND}` (pre-bucket) |
| `trace_chunk` | Chunk name, matches the chunk file: the year, `{YEAR}b` for the traces added in version 6, or `noise{YEAR}` for a noise window. Read it as text |
| `trace_start_time` | UTC time of sample 0, `YYYY-MM-DDTHH:MM:SS.ffffff`; versions 1 to 7 end it with `Z` |
| `trace_sampling_rate_hz` | 100.0 |
| `trace_dt_s` | 0.01 |
| `trace_npts` | Length of the trace on the reference axis |
| `trace_category` | `earthquake_local`, or `noise` for a noise window |
| `trace_completeness` | versions 1 to 7 only: `ok` in every row. Gaps were filled by interpolation when the SAC files were made and are not recorded, so no fraction can be given; padding of 5 s or more and dead components are in `rose_trace_flags.csv` |
| `trace_component_order` | `ZNE` (canonical SeisBench order) |
| `trace_native_sampling_rate_hz` | version 8: the sampling rate (Hz) of the raw record before the build resampled it to 100 Hz, from the header of the raw miniSEED record (`20.0`, `40.0`, `50.0`, `100.0` or `200.0`). A trace recorded at 20 Hz has no recorded signal above 10 Hz. A trace recorded at 200 Hz keeps every second raw sample, without an anti-alias filter (*Version 8*) |

### Picks
| Column | Description |
|---|---|
| `trace_p_arrival_sample`, `trace_s_arrival_sample` | sample index on the trace axis; empty (NaN) when there is no pick (SeisBench reads NaN as "no arrival"; dataset version 1 wrote `-1`, which its labellers read as an onset at sample 0); a negative value is a pick shortly before the trace start. 51 P picks lie 5 to 15 ms before the trace start, where the sample would be `-1`; the converter reads `-1` as no pick, so their sample is empty while their time is kept and `trace_p_in_window` is False |
| `trace_p_arrival_time`, `trace_s_arrival_time` | UTC ISO |
| `trace_p_status`, `trace_s_status` | `manual` or `repick` |
| `trace_p_snr_db`, `trace_s_snr_db` | Version 8: SNR of the label in dB, computed on the released trace with `rose.qc.label_snr_db` (definition in *Version 8*), one decimal; empty for a label outside the trace, less than 10 s after the trace start or less than 5 s before its end. Versions 1 to 7: the SNR that the build compared when it chose the pick time, a linear ratio despite the name (`final_snr` of the pick table, which version 8 leaves out; *Version 8*, *Pick table*) |
| `trace_p_repick_method` | version 8: `aic` where the RED-PAN P time was replaced by the time of the AIC minimum on the vertical component, `redpan` for the other repicked P labels, empty for analyst labels and for 3 repicked P labels whose method the build record does not show |
| `trace_p_in_window`, `trace_s_in_window` | bool |
| `trace_p_residual_s`, `trace_s_residual_s` | (final − theoretical) travel-time residual, s |
| `trace_p_theoretical_time`, `trace_s_theoretical_time` | theoretical arrival, UTC. Versions 1 to 5: from NonLinLoc. Version 6: origin time plus the travel time on the tables of the 1D model used for the relocation, from the released hypocentre, without station terms |
| `trace_p_manual_time`, `trace_s_manual_time` | manual catalog pick (if any), UTC |

The label of a trace is the row of `Enhanced_ROMPLUS_picks.csv` with the same
event, stream (`station_id`) and phase. In versions 1 to 5 the table also held
picks of another station code on some streams, so a pick
of another station code on the same stream could be the label (102 labels on 62
traces; see *Version 6*).

### Units / instrument response
| Column | Description |
|---|---|
| `trace_units` | what is stored on disk; always `"counts"` |
| `trace_unit_physical` | derived target, `"M/S"` or `"M/S**2"` |
| `trace_sensitivity_e`, `_n`, `_z` | per-component divisor (counts / sens → physical): the instrument sensitivity of the response in the station's file of `rose_stationxml.zip`, at the start time of that component |
| `trace_status_physical` | `ok`, `partial_response`, `missing_response` |
| `trace_missing_response_components` | comma list of components without response |

Use `RoSE.get_sample_physical(idx)` to divide by sensitivity in one call;
it raises on missing-response traces so you can filter or skip cleanly.

### Path
| Column | Description |
|---|---|
| `path_back_azimuth_deg` | back-azimuth, measured at the station and pointing to the source. This is the sense ObsPy's rotation routines expect. Checked against the coordinates: the released values match the station to source azimuth to 0.000 degrees |
| `path_ep_distance_km` | epicentral distance |
| `path_hyp_distance_km` | hypocentral distance |

### Station
| Column | Description |
|---|---|
| `station_network_code`, `station_code`, `station_location_code` | NET, STA, LOC |
| `station_channel` | Band (e.g. `BH`); per-component letter is appended at read time |
| `station_latitude_deg`, `station_longitude_deg`, `station_elevation_m` | from `RO_station.csv` (NaN if no station CSV was passed to the converter) |
| `station_region` | descriptive (empty string if no station CSV was passed to the converter) |

### Source (event)
| Column | Description |
|---|---|
| `source_id` | `event_index` |
| `source_origin_time` | catalog (relocated) origin time, UTC; versions 1 to 7 write a space in place of the `T` |
| `source_latitude_deg`, `source_longitude_deg`, `source_depth_km` | hypocenter of the solution named in `source_catalog` |
| `source_magnitude`, `source_magnitude_type` | preferred magnitude and the scale it is on. From version 5 it is the ROMPLUS ML, or the NIEP ML where ROMPLUS gives none, and the type is `ml`. Both are empty for the 77 events with neither (447 traces in version 5, 456 in version 6). In versions 2 to 4 the type is `mw` where a moment magnitude was measured, otherwise `ml`, empty if neither |
| `source_magnitude_author` | version 8: the catalogue of `source_magnitude`, `ROMPLUS` or `NIEP`; empty without a magnitude |
| `source_ml_romplus`, `source_mw_romplus` | ML and Mw of the ROMPLUS catalog. From version 5 they come from the ROMPLUS file of 2026-08-24 (18,295 events); see *Version 5* below |
| `source_ml_niep`, `source_mw_niep` | version 5 and later: ML of the NIEP analyst bulletin (19,076 events) and Mw of the NIEP FDSN event service (118 events, 2017 to 2020) |
| `source_magnitude_uncertainty`, `source_mw`, `source_mw_sigma`, `source_mw_quality`, `source_mw_nstations`, `source_mw_fc_hz`, `source_ml`, `source_ml_nstations`, `source_ml_warning` | versions 2 to 4 only: the moment and local magnitudes measured for this dataset and their quality fields ([`MAGNITUDES.md`](MAGNITUDES.md)). `source_magnitude_uncertainty` is `Mw_sigma` when the preferred magnitude is Mw. The integer fields are `-1` when the event has no magnitude on that scale |
| `source_catalog` | which hypocenter is given. Versions 1 to 5: `hypoDD_3D` / `SSST` / `ROMPLUS`. Versions 6 and 7: `hypoDD` / `ADLoc` / `ROMPLUS` (see *Version 6*). Version 8: `hypoDD` / `ADLoc` / `bulletin`; `bulletin` is the NIEP bulletin origin, which versions 6 and 7 called `ROMPLUS` |
| `source_gap_deg` | azimuthal gap |
| `source_tres_mae_s`, `source_tres_medae_s` | travel-time residual statistics. From version 6: the mean and the median of \|TRes\| over the event's picks that have a residual. Versions 1 to 7 name the second `source_tres_mad_s` (not a median absolute deviation, despite that name) |
| `source_nsta`, `source_npha` | stations / phases used. From version 6: the distinct station codes with a pick row of the event, and its pick rows. Empty in the noise rows from version 8 (`-1` before) |
| `source_origin_time_raw` | original (pre-relocation) ROMPLUS time |
| `source_latitude_raw_deg`, `source_longitude_raw_deg`, `source_depth_raw_km` | pre-relocation hypocenter |

## Bucketing

The default `GeometricBucketer` packs traces of similar length into the same
bucket (one HDF5 dataset). This trades a tiny amount of zero-padding for a
large reduction in HDF5 metadata overhead, which is the bottleneck for fast
random reads during training. With `bucket_size=1024` and ~19k traces per
year you end up with on the order of ~30 buckets per chunk.

## Working with chunks

`RoSE(path)` reads the chunk names from the `chunks` file (or, without that
file, from the file names) and concatenates the chunks into one logical
dataset. From dataset version 2 on there are also noise chunks (`noise2014` …
`noise2024`); `RoSE(path)` leaves them out, `RoSE(path, include_noise=True)`
loads both classes, and
`RoSE(path, chunks=[f"noise{y}" for y in range(2014, 2025)])` the noise alone.
Version 6 adds the chunks `2014b` … `2024b`, the traces added in version 6;
`RoSE(path)` loads them with the year chunks. SeisBench sorts chunk names, so
chunk `{year}b` follows chunk `{year}`.
Toolkit versions before v0.4.0, and a plain `seisbench.data.WaveformDataset`,
load every chunk; to keep the noise out, pass them
`chunks=[f"{y}{b}" for y in range(2014, 2025) for b in ("", "b")]` for version 6,
or `chunks=[str(y) for y in range(2014, 2025)]` for versions 1 to 5. To restrict
to a subset of years:

```python
data = RoSE(path)
data.filter(data.metadata["trace_chunk"].astype(str).str[:4].isin(["2018", "2019", "2020"]),
            inplace=True)
```

The published metadata carry a `split` column, `train`, `dev` or `test` (`val` in place of `dev` in versions 1 to 7), set
per event by `rose.splits.hash_split` (salt `ROMPLUS-singleEQ-v1`), so all
traces of one event share a split and a noise window has the split of its
reference event. 45 pairs of events are one earthquake entered twice, and 23 of
these pairs are in different splits; see *Earthquakes entered twice* below.
SeisBench calls the validation split `dev`: from version 8 its own
`WaveformDataset.dev()` finds it, while for versions 1 to 7 it finds no trace;
`RoSE.dev()` and `RoSE.train_dev_test()` take `val` and `dev` alike. For another split,
overwrite the column, e.g. by year:

```python
year = data.metadata["trace_chunk"].astype(str).str.extract(r"(\d{4})")[0]   # "2023" for 2023, 2023b and noise2023
data.metadata["split"] = "train"                            # replaces the published split
data.metadata.loc[year == "2023", "split"] = "dev"
data.metadata.loc[year == "2024", "split"] = "test"
```

## Conversion notes

* The converter reads only the alignment-finished waveforms produced by
  `create_HDF5.py`; **no** resampling or trimming happens here.
* Components are stacked **ZNE** on disk (canonical SeisBench order). No
  reordering is needed for PhaseNet / EQTransformer / PickBlue inputs.
* The published RoSE dataset stores **counts** only on disk; physical units
  are derivable per trace from the `trace_sensitivity_{e,n,z}` columns and
  the `trace_unit_physical` column.

## Version 8

Dataset version 8 changes columns of every table and keeps the data. The 33
HDF5 files, `chunks` and `rose_stationxml.zip` are those of version 7, and no
waveform, label time, label sample, split assignment or hypocenter changes.
The other 37 files (the event and pick tables, `rose_channel_epochs.csv`,
`rose_trace_flags.csv` and the 33 metadata files) are rewritten by
`relocation/25_release_tables.py` with the headers of `rose/schema.py`. Every
cell that the list below does not name keeps its text, and every file keeps its
rows and their order.

Rules for every file:

* Every time is written `YYYY-MM-DDTHH:MM:SS.ffffff`, in UTC, without a zone
  letter. Versions 1 to 7 end `trace_start_time`, `trace_reference_p_time` and
  the times of `rose_channel_epochs.csv` with `Z`, and write a space in
  `source_origin_time`. A trailing `Z` would make SeisBench read the earthquake
  times as zone aware and the empty noise times as naive, so that
  `source_origin_time` of a dataset with both classes would no longer be a
  datetime column.
* A missing value is an empty cell. Version 8 has no `-1` code.

Names changed (old name, new name):

| File | Version 7 | Version 8 |
|---|---|---|
| `Enhanced_ROMPLUS_catalog.csv` | `raw_az` | `raw_smaj_az` |
| `Enhanced_ROMPLUS_catalog.csv` | `TRes_MAD` | `TRes_MedAE` |
| `rose_channel_epochs.csv` | `sample_rate` | `sample_rate_hz` |
| `metadata*.csv` | `source_tres_mad_s` | `source_tres_medae_s` |

Columns added: `depth_at_limit_ADLoc` (event table), `repick_method` (pick
table), `trace_native_sampling_rate_hz`, `trace_p_repick_method` and
`source_magnitude_author` (metadata). Columns dropped: `trace_completeness`
(metadata, `ok` in every row), and in the noise metadata
`trace_screen_rule` and `trace_screen_pick_threshold` (the same text and `0.1`
in every row; *Noise chunks* gives both). Also dropped are the columns that the
build computed on data the release does not contain, which no user can
recompute from the released files: `final_snr` of the pick table (*Pick
table* below) and the nine `trace_screen_*` picker maxima of the noise
metadata (*Noise chunks*). Versions 1 to 7 keep these columns.

Values changed:

* The value `ROMPLUS` of `source` (event table, 3,178 events) and of
  `source_catalog` (27,881 traces) is now `bulletin`. These hypocenters are the
  origins of the NIEP bulletin (`raw_*`), and 75 of these events have no
  ROMPLUS row. `ROMPLUS` now names only the catalogue of `ML_ROMPLUS` and
  `Mw_ROMPLUS`.
* `split`: `val` is now `dev` (32,356 traces, 13,149 noise windows, 1,761
  rows of `rose_trace_flags.csv`).
* `trace_p_snr_db`, `trace_s_snr_db`: new values in dB (below).
* `back_azimuth`, `epi_dist`, `hyp_dist` of the pick table and `path_*` of the
  metadata are rounded to 3 decimals (0.001 degree, 1 m).
* `source_nsta`, `source_npha` of the noise rows: `-1` is now empty.
* `raw_time_err`, `raw_smaj`, `raw_smin`, `raw_smaj_az`, `raw_depth_err`:
  empty for the five events where the bulletin writes `-1` (2016_0000404,
  2016_0000531, 2016_0000605, 2016_0000719, 2016_0000809).

### Event table

The event table has 41 columns in groups: the event (`event_index`), the
adopted hypocenter (`time` to `source`), the magnitudes, the pick statistics of
the adopted hypocenter (`Nsta`, `Npha`, `gap`, `TRes_MAE`, `TRes_MedAE`), the
bulletin origin and its errors (`raw_*`), the ADLoc solution and its errors,
and the hypoDD solution and its errors. Each solution keeps its own errors,
since each method estimates them differently:

* hypoDD (`time_hypoDD` to `depth_hypoDD`, 15,774 events, including the 492
  crustal results that the release replaced by the bulletin origin) with
  `ERH_hypoDD`, `ERZ_hypoDD`, `ERT_hypoDD`: hypoDD's LSQR errors divided by
  2.7955, so one standard error (*Version 7*).
* ADLoc (`time_ADLoc` to `depth_ADLoc`, 19,158 events, adopted or not) with
  `ERH_ADLoc`, `ERZ_ADLoc`, `ERT_ADLoc`: standard errors of the linearized
  problem at the ADLoc solution. They are not capped: a solution that the
  release did not adopt can have a very large error (largest 216 km
  horizontal, 737 km vertical). `depth_at_limit_ADLoc` is `1` where the ADLoc
  depth lies at a limit of its range (786 events at 0 km, 2 at 198 km), and
  there `ERZ_ADLoc` is empty; `0` for the other ADLoc solutions; empty for the
  72 events without one.
* The bulletin origin (`raw_*`) with the values that the NIEP bulletin gives,
  as text: `raw_time_err` (s), the semi-major and semi-minor axes of the
  epicentre error ellipse `raw_smaj`, `raw_smin` (km), the azimuth of the
  semi-major axis `raw_smaj_az` (degrees clockwise from north, 0 to 180), the
  depth error `raw_depth_err` (km) and the rms of the residuals `raw_rms` (s).
  `raw_depth_err` is `0.0` where the bulletin fixed the depth
  (`raw_depth_fixed` = 1, 3,272 events). The bulletin does not state the
  confidence level of these errors. `raw_rms` is the bulletin's own and not
  comparable with `TRes_MAE`, which is computed over the release picks at the
  adopted hypocenter.

In version 7 the six `ER*` columns were filled only for the adopted solution.
In version 8 they belong to their solution, so the error of the adopted
hypocenter is `ER*_hypoDD` where `source` is `hypoDD`, `ER*_ADLoc` where it is
`ADLoc`, and none where it is `bulletin`. `ERH` is the mean of the east and
north standard errors. Neither method's errors include the error of the
velocity model. The relocated depths are in km below sea level; the bulletin
depth is as the bulletin gives it.

### Pick table

`repick_method` is `aic` for the 23,700 repicked P times that are the time of
the AIC minimum on the vertical component (the RED-PAN time was replaced when
the AIC time had the higher SNR), `redpan` for the other 146,313 repicked
times, and empty for the analyst times and for 3 repicked P times whose method
the build record does not show.

`final_snr` of versions 1 to 7 is not in version 8. It is the SNR that the
build compared when it chose between the analyst and the RED-PAN time, for the
time it kept: the RMS amplitude of the 5 s after the time over that of the 5 s
before, largest of the three components, after a 1 Hz high-pass filter and a
5 % taper of the RED-PAN input slice, rounded to 0.01. The slice starts 5 s
before the analyst P (10 s before the theoretical P without one), so the noise
window of most P times lies in the tapered start of the slice. Where
`repick_method` is `aic` the value comes from 1 s windows on the vertical
component of a 10 s slice and is not rounded. It is a linear ratio, and not
comparable between P and S or between the two methods. The RED-PAN input slice
is not part of the release, so the value cannot be recomputed from the released
traces. Select data on `trace_p_snr_db` and `trace_s_snr_db` instead.

### Metadata

`trace_p_snr_db` and `trace_s_snr_db` are recomputed for every label inside its
trace with `rose.qc.label_snr_db`:

1. the released trace (3 × `trace_npts` counts), each component with its mean
   removed and a 4th order Butterworth high-pass filter at 1 Hz applied in one
   forward pass over the whole trace, without a taper;
2. noise window: the 500 samples before the label sample; signal window: the
   500 samples from it;
3. a value only if the label lies at least 10 s after the trace start and at
   least 5 s before its end (233 P and 2 S labels lie closer);
4. a component counts only if neither window holds 100 or more equal samples
   in a row before the filter (padding, a dead channel) and its noise RMS is
   above zero;
5. the value is 20 log10 of the largest RMS ratio of the components that
   count, with one decimal.

202,304 P and 214,179 S labels have a value; the medians are 10.2 dB and
9.3 dB. 875 values exceed 60 dB (852 P, 23 S). The largest, 104.2 dB, is an S
label whose signal window holds a spike of one sample. Each of the 875 labels
was put in the first of these groups that it meets: 71 lie on traces listed in
`rose_trace_flags.csv`, 6 have a signal window with a spike of 3 samples or
fewer above half its peak, 24 have one component whose ratio is 30 times that
of the median component (16 of the 23 S labels), 38 have a noise window 10
times quieter than the 20 s before it, 715 (all P) have ratios within a factor
of 10 on all three components, and 21 remain, whose components differ by more
than a factor of 10 without one of them dominating. The 715 are records of
larger events (median magnitude 4.6) whose noise above 1 Hz is low (2 to 120
counts RMS, 5 to 95 % range). 69 values lie below −10 dB (42 P, 27 S, 61 of
them analyst labels): their noise window is louder than the signal window.
Compared with version 7, the values agree within
0.02 in log10 for 99.4 to 99.7 % of the S labels and for 98.8 % of the RED-PAN
P times without an analyst time, whose old slice started 10 s before the
theoretical P. Where the slice started 5 s before an analyst P, the old noise
window lay in its tapered start (*Pick table*): there the new ratio is 0.88
(analyst times), 0.94 (RED-PAN times) and 0.68 (AIC times) of the old one in
the median, and agrees within 0.02 for 4 to 14 %.

`trace_native_sampling_rate_hz` is read from the header of the raw miniSEED
record of each trace: 112,659 earthquake traces were recorded at 100 Hz,
99,260 at 20 Hz, 8,424 at 40 Hz, 1,737 at 200 Hz and 353 at 50 Hz (noise
windows: 52,013, 31,372, 4,674, 1,281 and 330). The response periods of
`rose_channel_epochs.csv` give another rate for 2,310 of the earthquake traces
and 1,589 of the noise windows, on 12 streams (for example RO.CPSR and RO.VASR
HH at 100 Hz where the records are at 200 Hz, SJ.BOVS and SJ.DJES BH at 20 Hz
where they are at 50 Hz, RO.MLR BH at 40 Hz where they are at 20 Hz):
`sample_rate_hz` there is the rate of the station metadata, not of the
record. The released waveforms agree with the raw header. Interpolation
between 20 Hz samples onto the 100 Hz axis leaves two of every five fourth
differences of the released samples at zero. This pattern appears in 3,999 of
4,000 random traces exactly where the raw header gives 20 Hz, and on the five
streams above whose rates are 20, 40 or 50 Hz it follows the raw header, not
the response periods. A trace recorded at 20 Hz has no recorded signal above
10 Hz, only images of the interpolation. Records at 200 Hz were brought to
100 Hz by keeping every second sample, without a low-pass filter: in 40 traces
and noise windows sampled over the seven 200 Hz streams, the released samples
equal every second raw sample up to float32 rounding. Energy between 50 and
100 Hz is therefore folded below 50 Hz in the 1,737 earthquake traces and
1,281 noise windows recorded at 200 Hz, in every data version.

`trace_p_repick_method` is `repick_method` of the trace's P row in the pick
table (22,099 `aic`, 57,597 `redpan`, and empty for 3 repicked P labels). `source_magnitude_author` is `ROMPLUS`
for 216,396 traces, `NIEP` for 5,581 and empty for 456. The earthquake and the
noise files have one column order; the noise files add their 4 columns at the
end.

The toolkit reads versions 1 to 8: `RoSE.dev()` takes `dev` and `val`, and
`rose.convert` reads `TRes_MedAE` or `TRes_MAD`. Code that compared
`trace_p_snr_db` with a threshold meant for versions 1 to 7 compared a linear
ratio: a threshold of 5 there is about 14 dB.

## Version 7

Dataset version 7 (2026-12-04) adds six columns to the event table
`Enhanced_ROMPLUS_catalog.csv`, after `Mw_NIEP`: the formal location and
origin time errors of the relocated hypocenters, as one standard error
(`docs/DATASET.md`, *Event attributes*). The other 20 columns are those of
version 6 byte for byte, and the other 71 files of the record are the files of
version 6. The metadata files, so the traces, labels and splits, do not change.

* `ERH_hypoDD`, `ERZ_hypoDD`, `ERT_hypoDD` (15,282 events with `source`
  `hypoDD`): hypoDD's errors of its LSQR solution, divided by 2.7955 because
  hypoDD writes them at the 95 % confidence level. The horizontal error is the
  mean of the east and north errors. hypoDD computes the origin time error but
  does not write it; `relocation/20_hypodd_time_errors.sh` adds it to the output
  and reruns hypoDD, which reproduces the released relocation byte for byte.
  LSQR errors are known to be too small (Waldhauser, 2001).
* `ERH_ADLoc`, `ERZ_ADLoc`, `ERT_ADLoc` (770 events with `source` `ADLoc`):
  ADLoc gives no error, so these are the standard errors of the linearized
  problem at the ADLoc solution, from the picks ADLoc used (within its 1.5 s
  residual limit) with the station terms (`relocation/21_location_errors.py`).
  `ERZ_ADLoc` is empty for the one event at the 198 km depth limit.
* The 3,178 bulletin hypocenters (`source` `ROMPLUS`) have no error values.
  Neither method's errors include the error of the velocity model.

From toolkit v0.6.0 the benchmark does not score a label whose
`trace_p_in_window` or `trace_s_in_window` is false (105 P labels of the test
split lie 0.005 to 0.1 s before the trace start); see
`phase_picking/results/README.md`.

## Version 6

Dataset version 6 has a new pick table, relocated hypocenters, the labels taken
from them, and a revised list of traces and noise windows. The waveforms of the
traces it shares with version 5 are the same files, and so are the splits.

* **Picks.** `final_arrival` is the RED-PAN-60s repick when the repick has a
  higher SNR than the analyst pick, or, where there is no analyst pick, when
  the repick lies within 3 s (P) or 5 s (S) of the earlier theoretical time;
  otherwise it is the analyst time. A repick more than 3 s (P) or 5 s (S) from
  the analyst time is never used. The pick table has 429,913 rows (analyst
  259,897, RED-PAN 170,016). 14,070 of the analyst rows are not in version 5,
  which did not keep the analyst time where the repick was too far from it or
  where the RED-PAN output had no row for the pick. No stream has a final S at
  or before its final P (both phases of 29 such streams are left out). The
  picks of the 21 RO.SCHL..HH records of 2022 whose Z file holds the record of
  RO.SCHLR, 3.4 km away, are left out (42 rows). `final_snr` and
  `trace_p_snr_db` are empty for three repicks that lie 0.05 to 0.07 s before
  the start of their record.
* **Relocated hypocenters.** Every event was relocated with ADLoc and hypoDD on
  travel-time tables of the 1D model of Koulakov et al. (2010, Table 2).
  `source` in the catalog and `source_catalog` in the metadata name the
  hypocenter given: `hypoDD` (15,282 events), `ADLoc` (770) or `ROMPLUS`, the
  bulletin origin (3,178). The theoretical times, residuals and path columns
  are those of the given hypocenter; `Nsta`, `Npha`, `gap`, `TRes_MAE` and
  `TRes_MAD` are computed from the released picks of the event at it (the 21
  events with left-out RO.SCHL..HH picks were located with those picks). The
  pick table has a new column `station_term` (the ADLoc station term of the
  site and phase) and the catalog a new column `raw_depth_fixed` (1 when the
  bulletin depth was fixed by the analyst).
* **New traces.** 3,234 traces of event and stream pairs that have picks but
  no trace in version 5 are in the chunks `{year}b` (`metadata{year}b.csv`,
  `waveforms{year}b.hdf5`), cut from the same SAC files with the steps of the
  other traces. The index of a version 5 trace shifts; join version 5 and
  version 6 rows by `trace_name_original`.
* **Picks of the stream's own station.** Every pick row has the station code
  of its stream, and a label is the pick row of the trace's event, stream and
  phase. The build had 147 more rows: picks of one station code made on the
  record of another station (TIR on GE.TIRR, BUC and BUC1 on each other's
  streams, SCHL on RO.SCHLR; 79 event and station pairs), because the script
  that wrote the SAC archive matched raw files by the first letters of the
  station code. They are left out; they had no residual and were never a
  label. No trace has a component file that holds another station's record.
* **Station files and responses.** `rose_stationxml.zip` holds 226 station
  files: 193 from the build's station folder, 17 from the operators' FDSN
  station services, and 16 from the version 5 archive (converted from a
  SeisComP inventory). Every sensitivity in the metadata equals the
  sensitivity of the channel epoch of its station file at the trace start.
  The 193 files of the station folder are the operator's export at channel
  level; their response stages were added from other StationXML of the same
  channels (same codes, sample rate, sensitivity and input unit; the same
  epoch, or for 153 epochs a longer one that holds it). 98.6 % of the
  earthquake components with a sensitivity use an epoch with stages; 22
  streams at 20 RO stations have the sensitivity only. At the sensitivity
  frequency the stages of RO.TLCR EH give 1.0104 times the stated sensitivity,
  and those of HU.MORH and HU.TRPA BH 1.0117 times. At RO.NEHR HH the station
  file and the metadata have the sensitivity and stages of the operator's
  earlier inventories (884663000.0), which the amplitudes agree with, not the
  export's 7077310000.0. The RO.BURAR BH rows from 2017-10-05 are
  `missing_response`: amplitudes computed with the operator's response of
  those channel epochs read several times low, so that response is left out
  of the station file. `rose_channel_epochs.csv` lists the 1,600 channel
  epochs that the traces and noise windows use, with the number of components
  on each and a flag (`ok`, `sensitivity_only`, `stage_gain_differs`,
  `not_used`, `partly_used`, `sensitivity_replaced`, `response_removed`). The operator files are those of the
  stations where 52 traces of the release, compared with the operators'
  waveforms of the same times, hold the operators' own counts (CZ.VRAC, GE.TIRR, HU.AMBH, HU.BSZH, HU.LTVH, HU.MORH, HU.TRPA, KO.BCA, KO.BZK, KO.CTYL, KO.EZN, KO.KDZE, KO.KLYT, KO.KTUT, KO.PHSR, KO.SILT and MN.BLY;
  7,864 rows). At the 16 stations whose file comes from the version 5
  archive, a row has a sensitivity only where that file and the operator's
  station file agree within 0.1 % on all three components (358 rows of
  CZ.MORC, GE.APE, GE.PSZ, MN.VTS, SJ.FRGS and SJ.GRUS). 1,331 rows at these
  33 stations are `missing_response`: SJ.BOVS and eight TU stations (878,
  no operator file), SJ.DJES (435, other or no values in the operator's file
  and no operator waveforms to compare), and 18 rows where the operator's file
  has no entry for the time. II.KIV and IU.ANTO (picks only) have no file.
* **Trace flags.** `rose_trace_flags.csv` lists the traces and noise windows
  with a faulty component, one row per trace and flag (11,960 rows, 11,698 of
  the 312,103 traces and noise windows; 1,384 earthquake traces and 318 noise
  windows of the test split): `constant` (a component with one value, 3,768
  traces, mostly RO.LELR HH N in 2023 and 2024 and BS.BLKB HH Z), `duplicate`
  (two components almost the same or inverted, 1,440, nearly always Z and N),
  `near_dead` (components that differ more than tenfold in their
  sample-to-sample change; the listed ones are the low ones, 6,596),
  `flat_5s` (identical samples for 5 s or more, 153) and `huge_value` (3).
  Join it to the metadata on `trace_name_original` and use it to leave out
  whole traces: in part of the `near_dead` rows the fault is in a component
  that is not listed. [`DATASET.md`](DATASET.md#trace-flag-list) gives the
  columns and the definitions. The list is not a full quality check.
* **Station positions** come from `RO_station.csv`. At 13 stations they differ
  from every StationXML epoch by more than 0.001 degree or 10 m, mostly because
  the provider files give the elevation about ten times too large (for example
  RO.MFTR: 980 m in the StationXML, 41 m in `RO_station.csv`). The metadata keep
  the `RO_station.csv` values.
* **Noise windows.** Every window meets the selection rules below with the
  version 6 picks and traces, except in the reference P of 12 windows
  (RO.SCHLR HN 10, RO.BUC EH 2): it was taken from one of the 147 pick rows
  that are left out, and the rules now give a reference P that differs by
  0.003 to 0.749 s. A window with an earthquake trace of the same
  event and stream has the position, region, response status and
  sensitivities of that trace; the others have those of their station and its
  station file. There is no IU.ANTO window:
  its horizontal channels BH1 and BH2 point to 196° and 286°.
* **Names.** Every `trace_name_original` has the form
  `{source_id}_{NET.STA.LOC.BAND}`.

73 version 5 traces are not in version 6 (train 52, val 10, test 11): 17 have
no label once the S-at-or-before-P streams are left out, 35 have no pick of
their own station code (RO.SCHLR..HN 33, GE.TIRR..BH 2), and 21 are the
RO.SCHL..HH records above. 23 version 5 noise windows are not in version 6
(train 19, val 3, test 1): 21 do not meet the selection rules with the version
6 picks and traces, and 2 are the IU.ANTO windows. Their samples remain in the
HDF5 files, and no metadata row points to them. Version 6 has 222,433
earthquake traces (train 157,256, val 32,356, test 32,821), 416,720 labels
inside the traces (P 202,537, S 214,183; RED-PAN share 39.15 %; test P 29,899,
test S 31,614) and 89,670 noise windows (train 63,205, val 13,149, test
13,316).

## Known issues in the earthquake traces

**One wrong sample at the end of 3,067 BH traces (repaired in version 4).** In
dataset versions 1 to 3, one or more components of 3,067 earthquake traces
(1.4 %) have one wrong sample at their end. All are BH traces recorded at 20 or
50 Hz and resampled to 100 Hz. The noise windows were resampled by linear
interpolation and are not affected. Version 4 repairs these traces and
recomputes the magnitudes; see *Version 4* below.

| End sample | Traces | train | val | test |
|---|---|---|---|---|
| infinite | 928 | 645 | 134 | 149 |
| finite; its step from the previous sample is more than 1,000 times the largest step elsewhere in the trace | 1,982 | 1,382 | 298 | 302 |
| finite; that step is 10 to 1,000 times the largest step | 157 | 112 | 19 | 26 |
| total | 3,067 | 2,139 | 451 | 477 |

These counts come from reading every trace on 2026-10-30. In a random sample
of 3,300 other traces, 9 BH traces had a milder case of the same defect, so
about 600 more traces may have one.

*Cause.* The data build resampled these traces with ObsPy's
`Trace.interpolate(100)`. Its default method, `weighted_average_slopes`, ends
in a C routine that does not check array bounds. When rounding of the absolute
time stamps puts the last output time a few millionths of a sample after the
last input sample, the routine reads one value past the end of its input
arrays. Whatever memory it reads sets the last output sample, which can be
infinite, NaN, very large, or slightly wrong. The build then replaced
non-finite samples with the trace's `np.nanmean`. That mean is itself infinite
when the trace holds an infinity, so the infinities stayed, and NaN samples
became the trace mean. The routine is unchanged in the current ObsPy version.

*Where.* The wrong sample is the last sample of the component. In a few traces
whose component ends in median padding, it is the last sample before the
padding. A second, rarer case has a different source: when the HDF5 files were
built, the three components were put on one time axis, and a component one
sample shorter than the others got its median value as its last sample. The
repair below treats that sample the same way; it accounts for 436 of the
components changed in version 4 (377 traces). Only 25 of the 3,067 traces in
the table have this case alone, all in the 10 to 1,000 times class (20 train,
4 val, 1 test).

*Effect.* Normalisation turns a trace with an infinite sample into NaN, so a
model returns no picks on it. A very large finite sample dominates the
amplitude near the end. After the 1-45 Hz band-pass used in the benchmark, the
nine models find 18 to 44 % fewer of the labels on such traces. On version 3,
the 544 affected test traces lower recall at threshold 0.30 by 0.001 to 0.005
for every model, and the order of the models does not change (measured by
rerunning the benchmark on version 4). Training
code that does not check for non-finite values can get a NaN loss when a window
reaches the end of an affected trace.

*Repair.* The function below replaces the wrong sample with the sample before
it. On the 3,067 traces it changes one sample in each of 6,232 components and
leaves no non-finite value. On 3,300 random other traces it changed only 10 BH
components, all with the same end defect.

```python
import numpy as np


def repair_trace_end(x, factor=10.0):
    """Repair the end-sample defect of RoSE dataset versions 1-3 in one (3, npts) trace."""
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

Apply it to the output of `dataset.get_waveforms(i)`, or register it as the
first augmentation of a SeisBench generator, before any window is cut:

```python
@generator.augmentation
def repair(state_dict):
    x, meta = state_dict["X"]
    state_dict["X"] = (repair_trace_end(x).astype(x.dtype), meta)
```

*Version 4.* Dataset version 4
([`10.5281/zenodo.23809729`](https://doi.org/10.5281/zenodo.23809729)) applies
`repair_trace_end` to every earthquake trace. It changes 6,773 samples in 6,771
components of 3,537 BH traces (2,475 train, 518 val, 544 test): the 3,067
traces above and 470 with a milder case. No other sample differs from version 3,
and no earthquake trace holds a non-finite sample. The repair is needed only for
versions 1 to 3.

Both magnitudes come from data with this defect: ML from these waveforms, and
Mw from SourceSpec fits of the SAC files the waveforms were made from, which hold
the same wrong samples (8,639 files of 3,385 events). Version 4 recomputes both.
Of the 19,188 events with Mw, Mw changes by more than 0.1 in 53 and by more than
0.2 in 11 (largest 1.57, event `2014_0001304`, whose version 3 Mw came from one
station). The cause is repaired channels that SourceSpec could not use before:
they now enter the fits and change its choice of outlier stations. On average
the changed values are no closer to and no farther from the ROMPLUS Mw. Quality
A rises from 11,656 to 11,713 events. 31 events gain an ML; ML changes by more
than 0.1 in 71 events (largest 0.61) and by about 0.002 in the others, because
the attenuation model is fitted again. The tables in
[`magnitudes/calibration/`](../magnitudes/calibration/) are those of the
version 4 fit. In `Enhanced_ROMPLUS_catalog.csv` the
columns `Mw`, `Mw_sigma`, `Mw_quality`, `Mw_nstations`, `Mw_fc_Hz`, `ML`,
`ML_nstations` and `ML_warning` change; in `Enhanced_ROMPLUS_picks.csv`, `Mw` and
`ML`; in the metadata files `source_mw`,
`source_mw_sigma`, `source_mw_quality`, `source_mw_nstations`,
`source_mw_fc_hz`, `source_ml`, `source_ml_nstations`, `source_ml_warning`,
`source_magnitude` and `source_magnitude_uncertainty`. The splits and all other
columns are those of version 3.

*Version 5.* Dataset version 5 has no magnitude measured for this dataset. Its
catalog, pick table and metadata files drop the measured columns listed above
and give the magnitudes of the two bulletins side by side. `ML_ROMPLUS` and
`Mw_ROMPLUS` come from the ROMPLUS file `romplus.txt` published by NIEP,
updated 2026-08-24. A ROMPLUS row is given to the event with the same bulletin
origin time (to 0.01 s) and epicentre (17,918 events). An event left over takes
the closest unused row within 5 s and 0.3 degrees (377 events). No row is given
to two events. 18,295 of the 19,230 events have ROMPLUS ML and Mw. Compared with
version 4, 15,086 events keep the same two values, 3,209 gain them, and 27 lose
them. Each of the 27 is one event of a pair in *Earthquakes entered twice*,
whose ROMPLUS row now goes to the other event only. `ML_NIEP` is the ML of the
NIEP analyst bulletin (19,076 events). `Mw_NIEP` is the Mw of the NIEP FDSN
event service (118 events from 2017 to 2020, all with ROMPLUS values). The
preferred magnitude `source_magnitude` is the ROMPLUS ML, or the NIEP ML for the
858 events that ROMPLUS does not list, and 77 events have no magnitude. The
response archive no longer contains `_merged_for_sourcespec.xml`, a merge of
the 211 station files made for the Mw calculation.
`magnitudes/mw/sourcespec/run_sourcespec.py` writes it from the station files
when it is missing. The waveform files, the splits and all other columns are
those of version 4.

**Earthquakes entered twice (all versions).** 45 pairs of events (90 events;
894 traces) are one earthquake listed twice in
the NIEP bulletin. Every
released pick was compared with the picks of all other events at the same
station and phase, whatever their origin times. In each pair the two events
have released arrivals within 1 s at two or more of the same station phases,
and their traces on the 297 station streams they share overlap
by at least 82 %. In 35 pairs the analyst picks are the same. In the other 10 the analyst
picks of one event are shifted by a median of 0.7 to 4.8 s, but the released
arrivals of the two events still agree within 1 s at two or more station
phases. The relocated origin times of the two events differ by less
than 5 s in every pair. Because the split is set by event, 23 pairs are in
different splits: 13 train and val, 8 train and test, and 2 val and test. They
share 181 pairs of traces across splits, of which 71 are test traces (0.2 % of
the 32,821 test traces). In 43 pairs only one event has ROMPLUS magnitudes. The published
benchmark uses the splits as released. Users who need strictly separate splits
can drop one event of each pair or move both events into one split.

Distinct earthquakes close in time also share records. 1,748 of the 32,821
test traces (5.3 %) overlap in
time a train or val trace of another event on the same stream. No noise window overlaps an earthquake trace of another
split.

| Event A | Event B | Analyst picks | Splits | Shared streams |
|---|---|---|---|---|
| `2014_0001272` | `2014_0001273` | shifted 2.5 s | **test / train** | 9 |
| `2015_0000224` | `2015_0000335` | shifted 2.9 s | **train / val** | 5 |
| `2015_0001304` | `2015_0001305` | shifted 4.8 s | train | 6 |
| `2015_0001550` | `2015_0001551` | same | train | 14 |
| `2015_0001692` | `2015_0001693` | same | **test / train** | 4 |
| `2016_0000020` | `2016_0000021` | same | train | 3 |
| `2016_0000041` | `2016_0000042` | same | train | 3 |
| `2016_0000055` | `2016_0000056` | same | **train / val** | 15 |
| `2016_0000404` | `2016_0000405` | same | train | 6 |
| `2016_0000422` | `2016_0000423` | same | train | 6 |
| `2016_0000531` | `2016_0000532` | same | **train / val** | 9 |
| `2016_0000687` | `2016_0000688` | same | **val / train** | 17 |
| `2016_0000719` | `2016_0000720` | same | **test / train** | 12 |
| `2016_0000809` | `2016_0000810` | same | **train / val** | 17 |
| `2016_0000931` | `2016_0000932` | shifted 1.2 s | train | 3 |
| `2016_0001090` | `2016_0001091` | same | **train / val** | 4 |
| `2016_0001115` | `2016_0001116` | same | train | 4 |
| `2016_0001134` | `2016_0001135` | same | **train / val** | 3 |
| `2016_0001142` | `2016_0001143` | same | train | 2 |
| `2016_0001150` | `2016_0001151` | same | train | 5 |
| `2016_0001290` | `2016_0001291` | shifted 0.7 s | train | 2 |
| `2016_0001310` | `2016_0001311` | same | **train / test** | 5 |
| `2016_0001328` | `2016_0001331` | same | train | 2 |
| `2016_0001372` | `2016_0001373` | same | **val / test** | 5 |
| `2016_0001383` | `2016_0001384` | same | **val / test** | 7 |
| `2016_0001602` | `2016_0001603` | same | **train / val** | 4 |
| `2016_0001604` | `2016_0001605` | same | train | 3 |
| `2016_0001725` | `2016_0001726` | same | train | 6 |
| `2017_0000295` | `2017_0000296` | shifted 2.9 s | **train / val** | 4 |
| `2017_0000679` | `2017_0000681` | same | train | 4 |
| `2017_0000694` | `2017_0000695` | same | train | 7 |
| `2017_0000704` | `2017_0000705` | same | **val / train** | 10 |
| `2017_0000744` | `2017_0000745` | shifted 1.5 s | **train / test** | 5 |
| `2017_0001159` | `2017_0001160` | same | train | 5 |
| `2017_0001180` | `2017_0001191` | shifted 1.0 s | train | 8 |
| `2017_0001202` | `2017_0001213` | shifted 0.8 s | **train / test** | 7 |
| `2017_0001224` | `2017_0001235` | shifted 1.1 s | train | 5 |
| `2017_0001305` | `2017_0001306` | same | train | 12 |
| `2018_0000219` | `2018_0000220` | same | **train / test** | 12 |
| `2018_0000716` | `2018_0000718` | same | **train / test** | 5 |
| `2018_0000866` | `2018_0000867` | same | train | 5 |
| `2018_0001025` | `2018_0001026` | same | **train / val** | 7 |
| `2020_0000683` | `2020_0000684` | same | **val / train** | 6 |
| `2020_0000875` | `2020_0000878` | same | train | 5 |
| `2023_0004052` | `2023_0004053` | same | **train / val** | 9 |

"Analyst picks" is `same` when the median shift of the analyst picks between
the two events is at most 0.5 s, and gives that median otherwise. "Shared streams" counts the station streams
with a trace of both events (297 in all).

## Noise chunks

Dataset version 3 (10.5281/zenodo.23681945) carries 89,693 noise windows in
the same layout, chunk names `noise2014` … `noise2024`
(`metadatanoise{YEAR}.csv`, `waveformsnoise{YEAR}.hdf5`). Version 2 has files
with the same names, but its noise metadata do not match its noise waveforms;
use version 3 or later. Version 6 has 89,670 windows; each meets the selection rules below with the
version 6 picks and traces, except in the reference P of 12 windows (see
*Version 6*). Each window is 100 s (10,000 samples, ZNE, counts)
taken from the 200 s of continuous data before the catalog P of a RoSE event
at one of its stations. Two windows per record were candidates: `pre100` ends
2 s before the reference P (the earlier of the repicked and the analyst P), or
at the end of the data when the record stops earlier (68 windows); `pre200`
starts at the record start, about 200 s before the reference P. The two
overlap by about 2 s.

A candidate was dropped when (1) any of four phase pickers (RED-PAN 60 s,
PhaseNet+, and the original EQTransformer and PhaseNet weights through
SeisBench 0.12.6) had a P or S probability peak above 0.1 inside it; (2) a
catalog pick (repicked or analyst, P or S) of another event at the same
station fell inside it or in the 60 s before it; (3) it overlapped the span
from the P arrival to the end of another event's earthquake trace at the same
station; (4) for `pre100`, a picker peak above 0.3 lay in the 30 s before it;
(5) it started within 3 h (6 h for M >= 7) after a large regional earthquake
(Aegean 2014, Amatrice and Norcia 2016, Bodrum-Kos 2017, Durres 2019, Samos
2020, the two Kahramanmaras events and Hatay 2023); (6) it overlapped a kept
window of another event at the same station or an earthquake trace of another
event in a different split. All surviving `pre100` windows were kept, then
`pre200` windows in increasing order of the record score (below) up to
the size budget: 55,845 `pre100` and 33,848 `pre200` windows (version 6: 55,830
and 33,840). That score is 0
for a record without any picker peak above 0.1, so those records came first,
in event and station order (26,862 of the `pre200` windows; version 6: 26,855);
the highest kept score is 0.152.

The pickers see a 200 s record in windows: EQTransformer leaves the last 4 s
of a `pre100` window and the first 5 s of a `pre200` window unscreened,
PhaseNet the last 1.5 s and the first 2.5 s; the other two pickers cover
them. "Noise" therefore means *no detected local arrival*, not *no
earthquake*: weak events below the pickers' sensitivity can remain, the
false-detection rate of the four screening pickers on this set is zero by
construction, every window lies 2-200 s before a catalogued event (the
sampling follows the seismicity, 2023 included), and the station and band
mix differs from the earthquake traces (more HH, fewer BH).

The metadata columns are those above with `trace_category = "noise"`, the
pick sample and time columns empty, `trace_*_in_window` False, and `path_*`
and `source_*` empty. In versions 2 to 7 `source_nsta` and `source_npha` hold
`-1`, and from version 8 they are empty too. `trace_native_sampling_rate_hz` is
filled. In versions 2 to 4, `source_mw_nstations`, `source_ml_nstations` and
`source_ml_warning` also hold `-1`. The earthquake tables never have `-1` in
`source_nsta` and `source_npha`. `station_*`, `trace_sensitivity_*`, `trace_unit_physical`,
`trace_status_physical` and `split` are copied from the earthquake trace of
the same event and station (same instrument at the same time), so a noise
window of a test event is in the test split; windows whose
station has no earthquake trace for that event take coordinates and
sensitivities from the StationXML archive. In version 6 a window with an earthquake trace of the same event and stream has
the position, region, response status and sensitivities of that trace, and the
others have those of their station and its station file (see *Version 6*).
`trace_name_original` is
`{event_index}_{NET.STA.LOC.BAND}_pre100` or `_pre200`. Additional columns:

| Column | Description |
|---|---|
| `trace_window_position` | `last` (`pre100`) or `first` (`pre200`) |
| `trace_reference_event_id` | the RoSE event whose P follows the window |
| `trace_reference_p_time` | the reference P arrival (earlier of repicked and analyst P), UTC; versions 2 to 7 end it with `Z` |
| `trace_end_to_reference_p_s` | seconds from the last sample to the reference P |
| `trace_screen_rule`, `trace_screen_pick_threshold` | versions 2 to 7 only, the same in every row: the rule "no P/S probability peak > 0.1 from any of the four pickers inside the window; no catalog pick of another event at the station inside or 60 s before; not in the post-P span of another event's trace; no picker peak > 0.3 in the 30 s before a last window; not within hours of a large regional earthquake; no time overlap with a kept window of another event or with an earthquake trace of another split" and its score threshold `0.1` (the rules above give them in full) |
| `trace_screen_record_max_score` | versions 2 to 7 only: the record score, the highest score of the P and S peaks above 0.1 that the four pickers found more than 1 s before the end of the 200 s record; 0 when there is no such peak (55,879 windows; version 6: 55,867) |
| `trace_screen_max_{p,s}_{redpan_60s,phasenetplus,eqtransformer,phasenet}` | versions 2 to 7 only: per-picker maxima over the 200 s record |

Version 8 leaves out the nine `trace_screen_*` score columns: they were
computed over the 200 s record, of which the window is 100 s, so they cannot be
recomputed from the released window.

Load the noise alone with `RoSE(path, chunks=[f"noise{y}" for y in range(2014, 2025)])`,
both classes with `RoSE(path, include_noise=True)`, and select on `trace_category`.

Known issues in the noise windows of versions 3 to 5 (the same noise waveforms):

* `station_location_code` is `0.0` instead of `00` in the two IU.ANTO windows
  `2016_0000415_IU.ANTO.00.BH_pre100` and `2022_0000708_IU.ANTO.00.BH_pre100`.
  Their horizontal channels BH1 and BH2 are stored as E and N, without a check
  of their orientation (they point to 196° and 286°). Version 6 has no IU.ANTO
  window.
* Rule (3) used only earthquake traces with a P pick. Five windows overlap, by
  8-25 s, the part after the S pick of another event's trace at the same
  station that has an S pick but no P pick; each starts 65-82 s after that S
  pick, and all five are in the train split:
  `2014_0001488_RO.CVDA..EH_pre200`, `2014_0001689_RO.ICOR..HH_pre100`,
  `2021_0000870_RO.SURR..HH_pre200`, `2023_0000194_RO.MDVR..BH_pre100` and
  `2023_0004586_RO.DEV..HH_pre100`. The ICOR, SURR and MDVR windows do not meet
  rule (3) with the version 6 picks and traces and are not in version 6; the
  CVDA and DEV windows are.
* `trace_status_physical` differs from the earthquake traces of the same
  station and band in 29 windows: 12 (RO.BIR, RO.BUC1, RO.ODBI and RO.TUDR, HH)
  are `missing_response` where those traces have a response, and 17 (GE.PSZ
  BH; GE.TIRR BH, HH and HN) are `ok` where those traces are
  `missing_response`. `station_region` is empty in 345 windows. In
  version 6 every window with an earthquake trace of the same event and stream
  (89,280) has that trace's status and sensitivities, and no region is empty.
