# Figures, Tables 3 and 4 and text numbers of the dataset paper

These scripts make Figs. 1 to 6, Tables 3 and 4 and the numbers in the text of the RoSE dataset paper that come from
the released files and the benchmark tables. They read two sources:

| Source | Path (environment variable) | Files read |
|---|---|---|
| The RoSE data record (version 8): the downloaded files in one folder, or with `chunks`, the metadata and the waveform files in a subfolder `rose/` | `ROSE_RELEASE` (default `data/`) | `Enhanced_ROMPLUS_catalog.csv`, `Enhanced_ROMPLUS_picks.csv`, `rose_channel_epochs.csv`, `rose_stationxml.zip`, `metadata*.csv`, `metadatanoise*.csv`, the waveform files (sizes, and the four traces of `fig_waveforms.py`) |
| The benchmark tables | `ROSE_RESULTS` (default `phase_picking/results/`) | `rose_picking.csv`, `rose_picking_manual_only.csv`, `rose_detection.csv`, `rose_noise_false_picks.csv`, and the picks of each model on the test traces in `predictions/` |

Station positions come from the release metadata, plus `relocation/stations_extra.csv` for the two pick
stations that have no waveforms (II.KIV and IU.ANTO). `text_numbers.py` and `table04_subsets.py` also read the table of duplicate events in
`docs/SEISBENCH_FORMAT.md`. The benchmark tables in `phase_picking/results/` are those of the benchmark on the
test subset of the release.

## Run

```bash
export ROSE_RELEASE=/path/to/record/files          # default: data/ of this checkout
export ROSE_RESULTS=/path/to/benchmark/results     # default: phase_picking/results/
export MARTIN_VP_NC=/path/to/martin2006.nc          # optional, see below
PYTHON=python bash paper/run_all.sh                 # outputs in outputs/paper/ (ROSE_PAPER_OUT)
```

`run_all.sh` stops at the first script that fails. The Python environment needs pandas, NumPy, matplotlib,
cartopy, h5py and SciPy (h5py and SciPy for `fig_waveforms.py` and the Martin version of Fig. 6). Cartopy downloads the Natural Earth
coastlines, borders, land and ocean on first use and keeps them in its data folder, so the first run needs a
network connection. The scripts were run with Python 3.12,
pandas 3.0.6, NumPy 2.3.5, matplotlib 3.11.2, cartopy 0.26.0, h5py 3.16.0 and SciPy 1.18.1.

| Script | Output | Reads |
|---|---|---|
| `fig01_map.py` | `Fig01_Map.{png,pdf}`, Fig. 1 of the paper | event table, pick table, station positions |
| `fig_waveforms.py` | `Fig_waveforms.{png,pdf}`, Fig. 2 | earthquake metadata, waveform files |
| `fig02_snr.py` | `Fig02_SNR.{png,pdf}`, Fig. 3 | earthquake metadata (`trace_{p,s}_snr_db`, `trace_{p,s}_status`) |
| `fig03_pick_stat.py` | `Fig03_Pick_stat.{png,pdf}`, Fig. 4 | event table, pick table (distances and back azimuths) |
| `fig04_catalog_stat.py` | `Fig04_Catalog_stat.{png,pdf}`, Fig. 5 | event table |
| `fig05_relocate.py` | `Fig05_Relocate_Koulakov.{png,pdf}` | event table (released and `raw_*` columns), `relocation/koulakov2010_table2.csv` |
| `fig05_relocate.py --vrancea-model martin` | `Fig05_Relocate.{png,pdf}`, Fig. 6 | the same, and the Martin et al. (2006) P model (`MARTIN_VP_NC`) |
| `table03_benchmark.py` | Table 3 values, printed | benchmark tables |
| `table04_subsets.py` | Table 4 values and the scores on subsets of the test labels (Sect. 3.2), printed | picks of each model on the test traces, `rose_picking.csv`, earthquake metadata, event table, `rose_trace_flags.csv` |
| `text_numbers.py` | the numbers of the text, one `key<TAB>value` line each | event table, pick table, metadata, response periods, StationXML archive, benchmark tables |

`run_all.sh` saves what each script prints in `outputs/paper/<script>.out`. The figure scripts print the
numbers that the captions and the text quote.

## Numbers of the paper that these scripts do not compute

Some numbers of the paper come from inputs that are not in the data record or in this repository:

- the analyst bulletin as supplied, for the arrivals that are not in the release and the reasons they were left
  out, and the RED-PAN search windows, for the counts of the search (Sect. 2.1);
- the ROMPLUS catalogue file, for its agreement with the bulletin (Sect. 2);
- the relocation runs of [`relocation/`](../relocation/README.md), for the counts of the relocation steps
  (Sect. 2.3);
- the training logs of the two RoSE models (Sect. 2.2 and Appendix B);
- the picker scores of the noise selection, for the counts of the first windows (Appendix F);
- the STEAD and INSTANCE metadata, available through SeisBench, for the comparison in the Introduction.

## Inputs that are not in this repository

The figure of the paper draws the three dimensional P model of Martin et al. (2006) behind the Vrancea
sections, with its 8.3 km/s contour. The model may not be redistributed, so this repository does not include
it. `MARTIN_VP_NC` names a local NetCDF file of it, with the variables `depth` (km), `latitude`, `longitude` and
`vp` (km/s) on a regular grid. `run_all.sh` makes this version only when the variable is set. Without it,
Fig. 6 is drawn on Table 2 of Koulakov et al. (2010), the one dimensional model of the relocation. Both
versions show that model's P and S velocities beside the relocated Gorj section.
