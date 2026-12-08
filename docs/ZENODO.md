# Zenodo records

RoSE uses separate records for software and data because their rights differ.

## Software record

The software record may contain the source code, tests, documentation,
calibration tables produced by the authors, and model files whose licenses
allow redistribution. It must not contain the compiled event catalog, phase
pick tables, waveform files, or StationXML files unless their redistribution
rights have been documented.

The GitHub to Zenodo integration creates a source archive from each tagged
release. Check the archive before publication because every tracked file is
included. Do not attach data files to the GitHub Release or the Zenodo software
record.

The archived v0.1.0 and v0.3.0 software records are restricted because their
source packages contained the compiled event catalog. The GitHub branch and the
release tags do not contain that file.

## Data record

The data record's files are restricted until the RoSE data paper is
accepted. The authors plan to release the current version under CC BY 4.0 at that time.

The CC BY 4.0 license for ROMPLUS 984--2022 covers the event catalog in that
release. It does not cover phase picks, waveforms, response metadata, or later
NIEP products.

## Data record versions

The concept DOI [`10.5281/zenodo.23153183`](https://doi.org/10.5281/zenodo.23153183)
always resolves to the newest version. Zenodo lists the versions without
version names.
[`SEISBENCH_FORMAT.md`](SEISBENCH_FORMAT.md#changes-between-versions) describes
the changes of each version and translates the column names of earlier
versions.

| Version | DOI | Published | Changes |
|---|---|---|---|
| 1 | [`10.5281/zenodo.23153184`](https://doi.org/10.5281/zenodo.23153184) | 2026-10-05 | earthquake traces (chunks `2014` … `2024`), event catalog, picks and StationXML |
| 2 | [`10.5281/zenodo.23495039`](https://doi.org/10.5281/zenodo.23495039) | 2026-10-20 | adds the noise chunks `noise2014` … `noise2024`. Its noise metadata do not match its noise waveforms, so do not use its noise chunks |
| 3 | [`10.5281/zenodo.23681945`](https://doi.org/10.5281/zenodo.23681945) | 2026-10-27 | replaces the 11 noise metadata files, `waveformsnoise2014.hdf5` and `waveformsnoise2016.hdf5`, so the noise metadata match the noise waveforms. The other 36 files are those of version 2 |
| 4 | [`10.5281/zenodo.23809729`](https://doi.org/10.5281/zenodo.23809729) | 2026-10-30 | repairs one wrong end sample in 3,537 BH earthquake traces (`waveforms2014.hdf5` … `waveforms2024.hdf5`) and recomputes Mw and ML (event table, pick table and the 11 earthquake metadata files). The other 24 files are those of version 3 |
| 5 | [`10.5281/zenodo.24268413`](https://doi.org/10.5281/zenodo.24268413) | 2026-11-16 | replaces the measured Mw and ML by the bulletin magnitudes (event table, pick table and the 22 metadata files) and removes `_merged_for_sourcespec.xml` from `rose_stationxml.zip`. The 22 waveform files and `chunks` are those of version 4 |
| 6 | [`10.5281/zenodo.24747987`](https://doi.org/10.5281/zenodo.24747987) | 2026-12-02 | new pick table, relocated hypocenters and the labels taken from them; 3,234 traces added in the chunks `2014b` … `2024b`; station files with response stages; new `rose_channel_epochs.csv` and `rose_trace_flags.csv`. 73 files. The 22 waveform files of version 5 are unchanged |
| 7 | [`10.5281/zenodo.24810302`](https://doi.org/10.5281/zenodo.24810302) | 2026-12-04 | adds the location and origin time errors of the hypoDD and ADLoc hypocenters to `Enhanced_ROMPLUS_catalog.csv`. The other 71 files are those of version 6 |
| 8 | [`10.5281/zenodo.24958794`](https://doi.org/10.5281/zenodo.24958794) | 2026-12-08 | new column set of the event table, pick table and metadata ([changes](SEISBENCH_FORMAT.md#changes-between-versions)): the bulletin errors and the ADLoc and hypoDD solutions in the event table, `repick_method`, `trace_native_sampling_rate_hz`, the label SNR in dB, `source` `bulletin` and split `dev`; no response for RO.BURAR BH before 2017-10-05. The 33 waveform files and `chunks` are those of version 7 |

## Release check

Before publishing or reopening a data record:

1. List every file and the fields it contains.
2. Record the source and license for each file.
3. Separate material with different licenses.
4. Confirm that the selected license permits copying, modification,
   redistribution, and commercial use when CC BY 4.0 is used.
5. Check the source archive and all GitHub Release assets before publication.

If raw waveforms cannot be redistributed, publish a station and time manifest
with retrieval code for the provider's FDSN or EIDA service. Do not move the
same unresolved files to another public repository.
