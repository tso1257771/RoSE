# RoSE native HDF5 schema (ROMPLUS-derived)

> **Most users want [`SEISBENCH_FORMAT.md`](SEISBENCH_FORMAT.md), not this.**
>
> This document describes the **intermediate** yearly HDF5 files that the
> upstream RoSE build pipeline writes from the relocated ROMPLUS catalog (one
> file per year, e.g. `outputs/hdf5_romplus/{YEAR}_ROMPLUS_{counts,physical}.h5`).
> The published dataset under `data/rose/` is the result of running
> [`rose.convert.convert_all`](../rose/convert.py) over these intermediate
> files — once converted, you don't need this schema. It's kept here so anyone
> rebuilding the published bundle from a fresh ROMPLUS catalog can match the
> input layout `convert_all` expects.

## Source tables

`convert_all` reads an event table. The phase pick table is an input of the build that writes the
intermediate files, whose station attributes carry the picks to `convert_all`. These tables are
not part of this repository or its GitHub releases. They are in the RoSE
data record on Zenodo, whose files are restricted until the RoSE data paper is
accepted. Until then, users must provide local copies that they are authorized
to use. The published ROMPLUS 984--2022 release covers event
catalog fields. It does not include phase picks, waveforms, or response files.

By default, the converter looks for the local file
`data/Enhanced_ROMPLUS_catalog.csv`. Use `--catalog-csv` to give another event
table path.

## Pick table

`Enhanced_ROMPLUS_picks.csv` has one row per event, stream and phase
(version 6).

| Column | Description |
|---|---|
| `event_index` | Event, as in the catalog |
| `station_id` | Stream `NET.STA.LOC.BAND` the pick was made on. The dataset has a trace of the pick only where the metadata list that event and stream |
| `station` | Station code of the pick, the STA of `station_id` (version 6; versions 1 to 5 also held picks of another station code on a few streams) |
| `phase_hint` | `p` or `s` |
| `manual_arrival` | Analyst arrival time (NIEP bulletin), UTC |
| `theo_arrival` | Origin time plus the travel time from the given hypocenter (version 6: tables of the 1D relocation model, no station terms); empty where `TRes` is empty |
| `back_azimuth`, `epi_dist`, `hyp_dist` | Station to source azimuth (degrees), epicentral and hypocentral distance (km); `hyp_dist` uses depth plus station elevation |
| `final_arrival` | Released arrival: the RED-PAN-60s repick or the analyst time (rule in SEISBENCH_FORMAT.md, *Version 6*), UTC |
| `TRes` | `final_arrival - theo_arrival` (s); empty at stations outside the relocation |
| `station_term` | Version 6: ADLoc station term (s) of the site and phase; `TRes - station_term` is the residual with the term |
| `final_snr` | SNR of `final_arrival`, a linear RMS amplitude ratio (5 s after over 5 s before); empty in 3 rows of version 6, repicks before the start of their record |
| `pick_source` | `manual` or `repick` (RED-PAN-60s) |

## Channel epoch list

`rose_channel_epochs.csv` (version 6) has one row for each of the 1,600
channel epochs of the station files that hold the start of an earthquake trace
or noise window (225 stations).

| Column | Description |
|---|---|
| `network`, `station`, `location`, `channel` | Codes of the channel, as in the station file. `channel` has the component letter; `location` is empty in every row |
| `start_time`, `end_time` | Start and end of the channel epoch, UTC; `end_time` is empty for an open epoch |
| `sample_rate`, `sensor` | Sample rate and sensor description of the station file |
| `input_unit`, `sensitivity`, `sensitivity_frequency_hz` | Input unit (`M/S` or `M/S**2`), instrument sensitivity (counts per input unit) and its frequency; empty where the file gives none |
| `response` | `stages` (response stages present), `sensitivity_only` or `none` |
| `stages_from` | Where the stages come from, and whether from the same epoch or a longer one that holds it |
| `stages_over_sensitivity` | Response of the stages at the sensitivity frequency, divided by the sensitivity |
| `earthquake_components`, `earthquake_components_without_sensitivity` | Components of earthquake traces on this epoch with a sensitivity in the metadata, and without one |
| `noise_components`, `noise_components_without_sensitivity` | The same for the noise windows |
| `flag` | See below |

| `flag` | Channel epochs | Meaning |
|---|---|---|
| `ok` | 1,474 | The metadata use the sensitivity, and the response stages are present |
| `sensitivity_only` | 69 | The metadata use the sensitivity; no source gives response stages (22 streams at 20 RO stations) |
| `not_used` | 36 | The station file has a sensitivity, the metadata give none |
| `stage_gain_differs` | 9 | The stages give more than 1 % more or less than the sensitivity (RO.TLCR, HU.MORH, HU.TRPA) |
| `response_removed` | 6 | RO.BURAR BH from 2017-10-05: the response is left out of the station file (see SEISBENCH_FORMAT.md, *Version 6*) |
| `partly_used` | 3 | The metadata give no sensitivity for some rows of the epoch (MN.VTS) |
| `sensitivity_replaced` | 3 | RO.NEHR HH: sensitivity and stages of the operator's earlier inventories (see SEISBENCH_FORMAT.md, *Version 6*) |

## Trace flag list

`rose_trace_flags.csv` (version 6) lists the traces and noise windows with a
faulty component: 11,960 rows for 11,698 traces and noise windows. A trace
with two flags has two rows. Join it to the metadata on `trace_name_original`.
The flags are computed from the released waveforms (100 samples per second,
counts).

| Column | Description |
|---|---|
| `trace_name_original` | Name of the trace or noise window, as in the metadata |
| `trace_chunk`, `trace_category`, `split` | As in the metadata |
| `station_network_code`, `station_code`, `station_location_code`, `station_channel` | Stream of the trace, as in the metadata |
| `flag` | See below |
| `components` | Letters Z, N, E separated by commas: the components with the fault. For `near_dead` the low components (the fault can be in another one); for `duplicate` each item is a pair (`ZN`, `ZE`, `NE`) |
| `note` | The measured values behind the flag |

| `flag` | Rows | Definition |
|---|---|---|
| `constant` | 3,768 | A component with one value over the whole trace |
| `duplicate` | 1,440 | Two components, neither constant, whose first differences have a correlation coefficient of 0.99 or more in size and a rank correlation coefficient of 0.5 or more in size; a negative coefficient is an inverted copy |
| `near_dead` | 6,596 | A component, not constant, whose median absolute first difference is below 10 % of the larger median of the other two components, and whose mean absolute first difference is below 10 % of their larger mean |
| `flat_5s` | 153 | A component, not constant, with 500 or more identical samples in a row (5 s) |
| `huge_value` | 3 | A component with a value above 2**31 in size |

Both measures of `duplicate` and `near_dead` vary without a gap, so each
threshold is a choice, and a trace just outside one is not listed; `note`
gives the measured values for a stricter or looser cut. `near_dead` marks the
trace, not the faulty component: use the list to leave out whole traces.

## Hierarchy

```
/<event_index>                                       group, attrs = catalog row
    /waveforms                                       group
        /<NET.STA.LOC.BAND>                          group, attrs = pick + geometry
            E   shape (npts,) float32   attrs       per-channel metadata
            N   shape (npts,) float32   attrs
            Z   shape (npts,) float32   attrs
```

### `event_index`

`YYYY_NNNNNNN`, e.g. `2014_0000001`. The four-digit prefix matches the file's
`year` and the seven-digit suffix is the original ROMPLUS event id.

### `<NET.STA.LOC.BAND>`

Band code is the first two characters of the channel (e.g. `BH`, `HH`, `EH`).
Only one band per station is kept per event: the strict-band selection from the
catalog SAC archive.

## Event attributes

| Attribute | Type | Description |
|---|---|---|
| `event_index` | str | `YYYY_NNNNNNN` |
| `time` | str | Catalog origin time of the solution named in `source` |
| `event_time_utc` | str | Same, kept as ISO string |
| `latitude`, `longitude`, `depth` | float | Hypocenter (deg, deg, km) |
| `ML_ROMPLUS`, `Mw_ROMPLUS` | float | ML and Mw of the ROMPLUS catalog. Versions 5 and 6 take them from the ROMPLUS file of 2026-08-24 (18,295 events). Not used to calibrate the measured magnitudes below |
| `ML_NIEP`, `Mw_NIEP` | float | Version 5 and later: ML of the NIEP analyst bulletin (19,076 events) and Mw of the NIEP FDSN event service (118 events) |
| `Mw` | float | Moment magnitude from S-wave spectral inversion (SourceSpec 1.8). 19,188 events |
| `Mw_sigma` | float | Combined station-scatter and systematic uncertainty (1 sigma) |
| `Mw_quality` | str | `A` (>=5 sites, std. err. < 0.15), `B` (>=3 sites), `C` (1-2 sites) |
| `Mw_nstations` | int (float64 when empty) | Distinct sites used |
| `Mw_fc_Hz` | float | Corner frequency. Reported only for Mw >= 3.5 (192 events); empty means not reported |
| `ML` | float | Local magnitude from Wood-Anderson amplitudes with per-station corrections. 18,361 events |
| `ML_nstations` | int (float64 when empty) | Stations used (minimum 3) |
| `ML_warning` | int (float64 when empty) | `0` normal, `1` amplitude quality warning (33 events) |
| `source` | str | Hypocenter solution. Versions 1 to 5: `hypoDD_3D`, `SSST`, `ROMPLUS`. Version 6: `hypoDD`, `ADLoc`, `ROMPLUS` (relocation on the 1D model of Koulakov et al. 2010; see SEISBENCH_FORMAT.md, *Version 6*) |
| `raw_time`, `raw_lat`, `raw_lon`, `raw_depth` | str/float | Original ROMPLUS solution |
| `raw_depth_fixed` | int | Version 6: 1 when the NIEP bulletin gives the depth with error 0.0 (depth fixed by the analyst), else 0 |
| `Nsta`, `Npha` | int | Versions 1 to 5: stations / phases used by the relocation. Version 6: the number of station codes with a pick row of the event, and the number of its pick rows (all rows of the pick table, including those without a residual) |
| `gap` | float | Azimuthal gap in degrees |
| `TRes_MAE`, `TRes_MAD` | float | Travel-time residual statistics (s). Version 6: mean and median of \|TRes\| over the event's picks with a residual (the second is not a median absolute deviation) |
| `ERH_hypoDD`, `ERZ_hypoDD`, `ERT_hypoDD` | float | Version 7: horizontal and depth error (km) and origin time error (s) of the hypoDD location, one standard error (hypoDD's errors divided by 2.7955; horizontal = mean of the east and north errors). Empty unless `source` is `hypoDD` |
| `ERH_ADLoc`, `ERZ_ADLoc`, `ERT_ADLoc` | float | Version 7: the same for the ADLoc location, standard errors of the linearized problem at the ADLoc solution. Empty unless `source` is `ADLoc`; `ERZ_ADLoc` is also empty for the event at the 198 km depth limit |
| `year` | int | Convenience |

`Mw` to `ML_warning` are the magnitudes measured for this dataset. They are in
data versions 2 to 4 only, and the converter writes the matching metadata
columns only when the event table has them.

**Which magnitude to use.** Data versions 5 and 6 have only the bulletin magnitudes.
Its preferred magnitude is the ROMPLUS ML, or the NIEP ML where ROMPLUS gives
none. The NIEP ML equals the ROMPLUS ML in 17,224 of the 18,218 events that
have both, and differs by more than 0.1 in 91. The two Mw columns differ: in
the 118 events with both, NIEP Mw and ROMPLUS Mw differ by 0.48 in the median
and by up to 1.44. ROMPLUS gives the same value for ML and Mw in 962 events, so
`Mw_ROMPLUS` is not an independent moment magnitude.

In versions 2 to 4, `Mw` is the default for anything where magnitude
stands for the size of the source, including ground-motion work and ML labels:
it is proportional to moment wherever the corner frequency is resolved and does
not saturate over this catalog's range. `ML` is provided for continuity with the
NIEP bulletin. The two scales are **not interchangeable** — ML rises about 1.32
(crustal) and 1.41 (intermediate-depth) magnitude units per unit of Mw, so their
completeness and b-values differ. Do not put both into one
frequency-magnitude distribution. ML's absolute level is anchored to Mw at
Mw 4.0, so ML - Mw = 0 there by construction and is not a check on either scale.

[`MAGNITUDES.md`](MAGNITUDES.md) describes both scales, their uncertainties and
the usual selections. `rose.magnitudes` applies them to an earthquake the
catalog does not contain, and `magnitudes/calibration/` holds the coefficients.

## Station attributes

| Attribute | Type | Description |
|---|---|---|
| `strict_station_id_band` | bool | Whether the band code was kept strict |
| `reference_starttime_utc` | str | Common UTC start across the three components |
| `sampling_rate_hz` | float | Always 100.0 |
| `npts` | int | Trace length on the reference axis |
| `missing_components` | str | Comma list, empty if all three present |
| `status_counts` | str | `ok` |
| `back_azimuth`, `epi_dist`, `hyp_dist` | float | Path geometry to source (deg, km, km) |
| `p_arrival_utc`, `s_arrival_utc` | str | Final pick UTC time |
| `p_arrival_sample`, `s_arrival_sample` | int | Sample index on the reference axis |
| `p_arrival_in_trace`, `s_arrival_in_trace` | bool | Whether the pick falls inside the trace |
| `pick_source_p`, `pick_source_s` | str | `manual` or `repick` (RED-PAN) |
| `final_snr_p`, `final_snr_s` | float | SNR of the chosen pick |
| `p_*`, `s_*` (long form) | various | Verbatim copy of the pick CSV row, prefixed |

The `p_*` / `s_*` long-form attributes preserve the entire pick row from
`Enhanced_ROMPLUS_picks.csv` (e.g. `p_manual_arrival`, `p_theo_arrival`,
`p_TRes`, `p_back_azimuth`, …) so no information is lost.

## Channel datasets

| Attribute | Type | Description |
|---|---|---|
| `channel_code` | str | Source channel, e.g. `BHZ` |
| `trace_starttime_utc` | str | Equal to `reference_starttime_utc` (alignment) |
| `units` | str | `counts` for `_counts.h5`, `M/S`/`M/S**2` for `_physical.h5` |
| `sensitivity_value` | float | Only on physical-units file: divisor that was applied |

## Alignment & resampling

For each station, the three SAC components (gaps already filled by linear
interpolation when the SAC files were made) are placed on one time axis from
the earliest start to the latest end of the three, each padded with its own
median where it has no data, then linearly interpolated onto a uniform 100 Hz
time axis. This gives a single
`(npts,)` length per station with the same reference start across components,
which is the invariant the SeisBench converter relies on to stack ENZ.

## Counts vs. physical

* `_counts.h5` keeps the raw integer-valued sample counts as `float32`.
* `_physical.h5` divides each component by its `instrument_sensitivity` from
  the StationXML response valid at the trace start time, giving velocity
  (`M/S`) for seismometers and acceleration (`M/S**2`) for accelerometers.
  Stations missing a response get `status_physical = "missing_response"` and
  no physical dataset.
