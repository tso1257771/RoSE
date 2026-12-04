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

The archived v0.1.0 and v0.3.0 software records are temporarily restricted
because their original source packages contained the compiled event catalog.
The current GitHub branch and release tags no longer contain that file. Publish
a corrected code-only Zenodo version only after checking the generated source
archive.

## Data record

The data record's files are restricted until the RoSE data paper is
accepted. The authors plan to release the current version under CC BY 4.0 at that time.

The CC BY 4.0 license for ROMPLUS 984--2022 covers the event catalog in that
release. It does not cover phase picks, waveforms, response metadata, or later
NIEP products.

## Data record versions

The concept DOI [`10.5281/zenodo.23153183`](https://doi.org/10.5281/zenodo.23153183)
always resolves to the newest version. Zenodo lists the versions without
version names:

| Version | DOI | Published | Changes |
|---|---|---|---|
| 1 | [`10.5281/zenodo.23153184`](https://doi.org/10.5281/zenodo.23153184) | 2026-10-05 | earthquake traces (chunks `2014` … `2024`), event catalog, picks and StationXML |
| 2 | [`10.5281/zenodo.23495039`](https://doi.org/10.5281/zenodo.23495039) | 2026-10-20 | adds the noise chunks `noise2014` … `noise2024`; the earthquake metadata leave missing picks empty instead of `-1` and give every time stamp fractional seconds. Its noise metadata do not match its noise waveforms, so do not use its noise chunks |
| 3 | [`10.5281/zenodo.23681945`](https://doi.org/10.5281/zenodo.23681945) | 2026-10-27 | replaces the 11 noise metadata files, `waveformsnoise2014.hdf5` and `waveformsnoise2016.hdf5`, so the noise metadata match the noise waveforms; the other 36 files are those of version 2 |
| 4 | [`10.5281/zenodo.23809729`](https://doi.org/10.5281/zenodo.23809729) | 2026-10-30 | repairs one wrong end sample in 3,537 BH earthquake traces (`waveforms2014.hdf5` … `waveforms2024.hdf5`) and recomputes Mw and ML (`Enhanced_ROMPLUS_catalog.csv`, `Enhanced_ROMPLUS_picks.csv` and the 11 earthquake metadata files), with a new `SHA256SUMS`; see `docs/SEISBENCH_FORMAT.md`, "Known issues in the earthquake traces". The other 24 files are those of version 3 |
| 5 | [`10.5281/zenodo.24268413`](https://doi.org/10.5281/zenodo.24268413) | 2026-11-16 | removes the Mw and ML measured for this dataset and gives the bulletin magnitudes instead: the ROMPLUS ML and Mw of the ROMPLUS file of 2026-08-24 and the NIEP ML and Mw (`Enhanced_ROMPLUS_catalog.csv`, `Enhanced_ROMPLUS_picks.csv` and the 22 metadata files). Removes `_merged_for_sourcespec.xml` from `rose_stationxml.zip`. New `SHA256SUMS`; see `docs/SEISBENCH_FORMAT.md`, "Version 5". The 22 waveform files and `chunks` are those of version 4 |
| 6 | [`10.5281/zenodo.24747987`](https://doi.org/10.5281/zenodo.24747987) | 2026-12-02 | new pick table, which keeps the analyst time where the repick is not used (429,913 rows); hypocenters relocated with ADLoc and hypoDD on a 1D model, with the labels and the hypocenter columns of the 22 earthquake metadata files taken from the new tables; 3,234 traces added in the chunks `2014b` … `2024b` (`metadata{year}b.csv`, `waveforms{year}b.hdf5`); station files with response stages (`rose_stationxml.zip`) and the response columns of all 33 metadata files; two new list files, `rose_channel_epochs.csv` and `rose_trace_flags.csv`. 73 files with a new `SHA256SUMS`; see `docs/SEISBENCH_FORMAT.md`, "Version 6". The 22 waveform files of version 5 are unchanged |
| 7 | [`10.5281/zenodo.24810302`](https://doi.org/10.5281/zenodo.24810302) | 2026-12-04 | adds six columns to `Enhanced_ROMPLUS_catalog.csv`: the formal location and origin time errors of the hypoDD and the ADLoc hypocenters, as one standard error (`ERH_*`, `ERZ_*`, `ERT_*`); new `SHA256SUMS`; see `docs/SEISBENCH_FORMAT.md`, "Version 7". The other 71 files are those of version 6 |

The `chunks` file of versions 2 to 7 lists the year chunks and the noise
chunks, and in versions 6 and 7 also the chunks `2014b` … `2024b`. Toolkit v0.4.0 and later load only the earthquake traces unless
`include_noise=True` is passed. Older toolkit versions load every chunk in the
file; pass them `chunks=[str(y) for y in range(2014, 2025)]` to keep the noise
out.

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
