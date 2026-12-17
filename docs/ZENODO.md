# Zenodo records and data versions

## Software record

[`10.5281/zenodo.20250669`](https://doi.org/10.5281/zenodo.20250669) holds the
source archive of each tagged release of this repository. It contains no data
files.

## Data record

[`10.5281/zenodo.23153183`](https://doi.org/10.5281/zenodo.23153183) holds the
dataset. The record page states the access conditions and the license of the
files.

The CC BY 4.0 license for ROMPLUS 984–2022 covers the event catalog in that
release. It does not cover phase picks, waveforms, response metadata, or later
NIEP products.

## Data record versions

The concept DOI above always resolves to the newest version. Zenodo lists the
versions without version names. [`SEISBENCH_FORMAT.md`](SEISBENCH_FORMAT.md)
describes the newest version.

| Version | DOI | Published | Changes |
|---|---|---|---|
| 1 | [`10.5281/zenodo.23153184`](https://doi.org/10.5281/zenodo.23153184) | 2026-10-05 | Earthquake chunks `2014` … `2024`, event table, pick table and station files |
| 2 | [`10.5281/zenodo.23495039`](https://doi.org/10.5281/zenodo.23495039) | 2026-10-20 | Adds the noise chunks. Their metadata do not match their waveforms, so do not use them |
| 3 | [`10.5281/zenodo.23681945`](https://doi.org/10.5281/zenodo.23681945) | 2026-10-27 | Noise metadata and two noise waveform files replaced, so that they match |
| 4 | [`10.5281/zenodo.23809729`](https://doi.org/10.5281/zenodo.23809729) | 2026-10-30 | Repairs the end sample of 3,537 BH traces ([below](#one-wrong-end-sample-in-versions-1-to-3)) and recomputes the measured Mw and ML |
| 5 | [`10.5281/zenodo.24268413`](https://doi.org/10.5281/zenodo.24268413) | 2026-11-16 | Bulletin magnitudes in place of the measured ones |
| 6 | [`10.5281/zenodo.24747987`](https://doi.org/10.5281/zenodo.24747987) | 2026-12-02 | New pick table, relocated hypocenters and the labels taken from them, 3,234 more traces (chunks `{YEAR}b`), station files with response stages, `rose_channel_epochs.csv` and `rose_trace_flags.csv` |
| 7 | [`10.5281/zenodo.24810302`](https://doi.org/10.5281/zenodo.24810302) | 2026-12-04 | Location and origin time errors in the event table |
| 8 | [`10.5281/zenodo.24958794`](https://doi.org/10.5281/zenodo.24958794) | 2026-12-14 | New columns in every table, label SNR in dB, split `dev`, no response for RO.BURAR BH |
| 9 | [`10.5281/zenodo.25269923`](https://doi.org/10.5281/zenodo.25269923) | 2026-12-17 | One earthquake chunk per year. Traces, labels and tables are those of version 8 |

## Reading earlier versions

The toolkit reads versions 1 to 9. `RoSE.dev()` and `RoSE.train_dev_test()`
take `val` (versions 1 to 7) and `dev` alike. SeisBench's own
`WaveformDataset.dev()` finds no trace in versions 1 to 7. In version 1 a
missing label sample is `-1`, which SeisBench labellers read as an onset at
sample 0. It is empty in later versions.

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
  `0.1` in every row, see [Noise chunks](SEISBENCH_FORMAT.md#noise-chunks)). Also dropped are the
  columns computed on data that the release does not contain: `final_snr` of
  the pick table (the ratio compared in the choice of the label time, see
  [Pick table](SEISBENCH_FORMAT.md#pick-table)), and the record score
  `trace_screen_record_max_score` and the eight per picker maxima
  `trace_screen_max_{p,s}_{redpan_60s,phasenetplus,eqtransformer,phasenet}` of
  the noise metadata, computed over the 200 s record of which the window is
  100 s.
* `trace_p_snr_db` and `trace_s_snr_db` are recomputed in dB
  ([Label SNR](SEISBENCH_FORMAT.md#label-snr)). In versions 1 to 7 they hold `final_snr`, a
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
  ([Station files and responses](SEISBENCH_FORMAT.md#station-files-and-responses)). In version 7
  the channel epochs before 2017-10-05 had one.

**Version 9.** The traces of the chunks `{YEAR}b` are in the chunks `{YEAR}`,
after the traces that were there. The 3,234 traces have a new `trace_chunk` in
the metadata and in `rose_trace_flags.csv`, and all but five of them have a new
`trace_name`. Every other value and the order of the traces are those
of version 8. Join the two versions on
`trace_name_original`. The noise files, the event table, the pick table, the
station files and `rose_channel_epochs.csv` are the files of version 8.

### One wrong end sample in versions 1 to 3

In versions 1 to 3, one or more components of 3,067 earthquake traces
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
