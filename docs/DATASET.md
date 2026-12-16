# RoSE dataset

RoSE holds waveforms of Romanian local earthquakes of 2014 to 2024 in
SeisBench format, with phase labels, an event table, a pick table and station
files. This page gives the content
of data version 8 and where each part comes from.
[`SEISBENCH_FORMAT.md`](SEISBENCH_FORMAT.md) describes every file and column.

The files are in the RoSE data record on Zenodo
([`10.5281/zenodo.23153183`](https://doi.org/10.5281/zenodo.23153183)), not in
this repository. They are restricted until the RoSE data paper is accepted.
Until then, users must provide local copies that they are authorized to use.
The published ROMPLUS 984–2022 release covers event catalog fields. It does
not include phase picks, waveforms, or response files.

## Content

| Item | Number |
|---|---|
| Events | 19,230, of which 19,228 have waveforms (`2014_0001698` and `2020_0000816` have no recording with all three components) |
| Earthquake traces | 222,433: train 157,256, dev 32,356, test 32,821 |
| Labels inside the traces | 416,720: P 202,537, S 214,183, of which 39.15 % are repicked times (RED-PAN-60s, or the AIC minimum for some P labels). Test split: P 29,899, S 31,614 |
| Pick table | 429,913 rows: 259,897 analyst times, 170,016 repicked times (RED-PAN-60s times, of which 23,700 P times were replaced by the time of the AIC minimum) |
| Noise windows of 100 s | 89,670: train 63,205, dev 13,149, test 13,316 |
| Adopted hypocenter | hypoDD 15,282 events, ADLoc 770, NIEP bulletin 3,178 |
| Magnitudes | ROMPLUS ML and Mw 18,295 events, NIEP ML 19,076, NIEP Mw 118, no magnitude 77 |
| Station files | 226 stations, 1,600 channel epochs used by the traces |
| Instrument sensitivity | Earthquake traces: all three components 216,029, vertical only 144, none 6,260. Noise windows: all three 87,812, none 1,858 |
| Raw sampling rate | Earthquake traces: 100 Hz 112,659, 20 Hz 99,260, 40 Hz 8,424, 200 Hz 1,737, 50 Hz 353. Noise windows: 52,013, 31,372, 4,674, 1,281 and 330 |
| Traces with a faulty component | 11,698 traces and noise windows (`rose_trace_flags.csv`) |

All traces are stored at 100 Hz, in counts, with the components Z, N, E. The
split is set per event, so all traces of one event share a split
([`SEISBENCH_FORMAT.md`](SEISBENCH_FORMAT.md#chunks-and-splits)).

## Sources

| Part | Source |
|---|---|
| Bulletin origins | The NIEP analyst bulletin of 2014 to 2024, kept in the `raw_*` columns. For most events they equal the origins of the ROMPLUS catalog file updated 2026-08-24 |
| Hypocenters | Located with ADLoc and station terms and relocated with hypoDD on a 1D model ([`relocation/README.md`](../relocation/README.md)). The other 3,178 events keep the bulletin origin |
| Magnitudes | ML and Mw of the ROMPLUS catalog and of NIEP, side by side ([Magnitudes](SEISBENCH_FORMAT.md#magnitudes)) |
| Analyst picks | Supplied separately by Alexandru Mărmureanu for this study. They are not part of ROMPLUS |
| Repicks | RED-PAN-60s, searched within 3 s (P) and 5 s (S) of the analyst pick, or of the theoretical arrival (NonLinLoc, 3D model) when the analyst phase is missing. The label is the time with the higher SNR, and a theoretical time is never used ([Pick table](SEISBENCH_FORMAT.md#pick-table)) |
| Waveforms | The catalog SAC archive, resampled to 100 Hz on one time axis per station ([Alignment and resampling](#alignment-and-resampling)) |
| Station files | Operator exports with response stages added, the operators' FDSN station services, and a converted SeisComP inventory ([Station files and responses](SEISBENCH_FORMAT.md#station-files-and-responses)) |

## Native HDF5 schema

`rose.convert.convert_all` writes the SeisBench files from intermediate yearly
HDF5 files, one per year, for example
`outputs/hdf5_romplus/{YEAR}_ROMPLUS_{counts,physical}.h5`. This section
describes their layout for anyone who rebuilds the SeisBench files. Users of
the data record do not need it.

`convert_all` reads these files and an event table. The pick table is an input
of the build that writes the intermediate files, and their station attributes
carry the picks to `convert_all`. The event table supplies the magnitudes. By
default the converter looks for `data/Enhanced_ROMPLUS_catalog.csv`. Use
`--catalog-csv` to give another path.

### Hierarchy

```
/<event_index>                                       group, attrs = catalog row
    /waveforms                                       group
        /<NET.STA.LOC.BAND>                          group, attrs = pick + geometry
            E   shape (npts,) float32   attrs       per-channel metadata
            N   shape (npts,) float32   attrs
            Z   shape (npts,) float32   attrs
```

`event_index` is `YYYY_NNNNNNN`, for example `2014_0000001`. The four digit
prefix matches the file's year, and the seven digit suffix is the original
ROMPLUS event id. The band code of `<NET.STA.LOC.BAND>` is the first two
characters of the channel (for example `BH`, `HH`, `EH`). One band per station
is kept per event, from the catalog SAC archive.

### Event attributes

The attributes of an event group are its row of the event table
([Event table](SEISBENCH_FORMAT.md#event-table)), plus `event_time_utc` (the
origin time as ISO text) and `year`. `convert_all` takes the hypocenter,
`source`, `raw_time`, `raw_lat`, `raw_lon`, `raw_depth`, `Nsta`, `Npha`,
`gap`, `TRes_MAE` and `TRes_MedAE` (or `TRes_MAD`) from them.

### Station attributes

| Attribute | Type | Description |
|---|---|---|
| `strict_station_id_band` | bool | Whether the band code was kept strict |
| `reference_starttime_utc` | str | Common UTC start across the three components |
| `sampling_rate_hz` | float | Always 100.0 |
| `npts` | int | Trace length on the reference axis |
| `missing_components` | str | Components missing, separated by commas, empty if all three are present |
| `status_counts` | str | `ok` |
| `back_azimuth`, `epi_dist`, `hyp_dist` | float | Path geometry to the source (deg, km, km) |
| `p_arrival_utc`, `s_arrival_utc` | str | Label time, UTC |
| `p_arrival_sample`, `s_arrival_sample` | int | Sample index on the reference axis |
| `p_arrival_in_trace`, `s_arrival_in_trace` | bool | Whether the label falls inside the trace |
| `pick_source_p`, `pick_source_s` | str | `manual` or `repick` (RED-PAN) |
| `final_snr_p`, `final_snr_s` | float | SNR of the chosen pick |
| `p_*`, `s_*` | various | Copy of the pick table row, prefixed |

The `p_*` and `s_*` attributes keep the whole row of `Enhanced_ROMPLUS_picks.csv`
(for example `p_manual_arrival`, `p_theo_arrival`, `p_TRes`, `p_back_azimuth`).

### Channel datasets

| Attribute | Type | Description |
|---|---|---|
| `channel_code` | str | Source channel, for example `BHZ` |
| `trace_starttime_utc` | str | Equal to `reference_starttime_utc` |
| `units` | str | `counts` for `_counts.h5`, `M/S` or `M/S**2` for `_physical.h5` |
| `sensitivity_value` | float | Only in the physical units file: the divisor that was applied |

### Alignment and resampling

For each station, the three SAC components (gaps already filled by linear
interpolation when the SAC files were made) are placed on one time axis from
the earliest start to the latest end of the three, each padded with its own
median where it has no data. Components not recorded at 100 Hz were resampled
to 100 Hz with the default method of ObsPy's `Trace.interpolate`, without a
low-pass filter ([Sampling rates](SEISBENCH_FORMAT.md#sampling-rates)). This gives one length per station with the same start on every
component, which the SeisBench converter needs to stack the components.

### Counts and physical units

* `_counts.h5` keeps the raw sample counts as `float32`.
* `_physical.h5` divides each component by the instrument sensitivity of the
  StationXML response valid at the trace start time, giving velocity (`M/S`)
  for seismometers and acceleration (`M/S**2`) for accelerometers. Stations
  without a response get `status_physical = "missing_response"` and no
  physical dataset.
