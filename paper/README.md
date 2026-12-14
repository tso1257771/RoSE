# Figures, Table 3 and text numbers of the dataset paper

These scripts make Figs. 1 to 5, the values of Table 3 and numbers quoted in the text of the RoSE dataset paper,
from the released files and the benchmark tables. They read two sources:

| Source | Path (environment variable) | Files read |
|---|---|---|
| The RoSE data record (version 8): the downloaded files in one folder, or with `chunks`, the metadata and the waveform files in a subfolder `rose/` | `ROSE_RELEASE` (default `data/`) | `Enhanced_ROMPLUS_catalog.csv`, `Enhanced_ROMPLUS_picks.csv`, `rose_channel_epochs.csv`, `rose_stationxml.zip`, `metadata*.csv`, `metadatanoise*.csv`, the waveform files (sizes, and the four traces of `fig_waveforms.py`) |
| The benchmark tables | `ROSE_RESULTS` (default `phase_picking/results/`) | `rose_picking.csv`, `rose_picking_manual_only.csv`, `rose_detection.csv`, `rose_noise_false_picks.csv`, and the picks of each model on the test traces in `predictions/` |

Station positions come from the release metadata, plus `relocation/stations_extra.csv` for the two pick
stations that have no waveforms (II.KIV and IU.ANTO). `text_numbers.py` and `subset_scores.py` also read the table of duplicate events in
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
cartopy, h5py and SciPy (h5py and SciPy for `fig_waveforms.py` and the Martin version of Fig. 5). Cartopy downloads the Natural Earth
coastlines, borders, land and ocean on first use and keeps them in its data folder, so the first run needs a
network connection. The scripts were run with Python 3.12,
pandas 3.0.6, NumPy 2.3.5, matplotlib 3.11.2, cartopy 0.26.0, h5py 3.16.0 and SciPy 1.18.1.

| Script | Output | Reads |
|---|---|---|
| `fig01_map.py` | `Fig01_Map.{png,pdf}`, Fig. 1 of the paper | event table, pick table, station positions |
| `fig02_snr.py` | `Fig02_SNR.{png,pdf}`, Fig. 2 | earthquake metadata (`trace_{p,s}_snr_db`, `trace_{p,s}_status`) |
| `fig03_pick_stat.py` | `Fig03_Pick_stat.{png,pdf}`, Fig. 3 | event table, pick table (distances and back azimuths) |
| `fig04_catalog_stat.py` | `Fig04_Catalog_stat.{png,pdf}`, Fig. 4 | event table |
| `fig05_relocate.py` | `Fig05_Relocate_Koulakov.{png,pdf}` | event table (released and `raw_*` columns), `relocation/koulakov2010_table2.csv` |
| `fig05_relocate.py --vrancea-model martin` | `Fig05_Relocate.{png,pdf}`, Fig. 5 | the same, and the Martin et al. (2006) P model (`MARTIN_VP_NC`) |
| `table03_benchmark.py` | Table 3 values, printed | benchmark tables |
| `text_numbers.py` | numbers of the text, one `key<TAB>value` line each | event table, pick table, metadata, response periods, StationXML archive, benchmark tables |

Two more scripts make material that the paper does not show:

| Script | Output | Reads |
|---|---|---|
| `fig_waveforms.py` | `Fig_waveforms.{png,pdf}`, four example traces with their labels | earthquake metadata, waveform files |
| `subset_scores.py` | recall by source depth, F1 without the flagged traces and without the traces of duplicate events, and recall against the analyst times, printed | picks of each model on the test traces, `rose_picking.csv`, earthquake metadata, event table, `rose_trace_flags.csv` |

`run_all.sh` saves what each script prints in `outputs/paper/<script>.out`. The figure scripts print the
numbers that the captions and the text quote.

## Numbers of the paper that these scripts do not compute

Some numbers of the paper come from inputs that are not in the data record or in this repository:

- the analyst bulletin, for the arrivals that are not in the release and the reasons they were left out, and
  the RED-PAN search windows, for the counts of the search;
- the ROMPLUS catalogue file and the NIEP bulletin, for the counts of events by the source of their parameters;
- the relocation runs of [`relocation/`](../relocation/README.md), for the counts of the relocation steps;
- the training logs of the two RoSE models;
- the picker scores of the noise selection, for the counts of the windows that were screened;
- the event waveform files from which the traces were cut, for the recordings that start at the P arrival.

The counts of the P times at the first sample of a trace follow from the rule in
[`docs/SEISBENCH_FORMAT.md`](../docs/SEISBENCH_FORMAT.md#known-issues-in-the-earthquake-traces).

## Inputs that are not in this repository

The figure of the paper draws the three dimensional P model of Martin et al. (2006) behind the Vrancea
sections, with its 8.3 km/s contour. The model may not be redistributed, so this repository does not include
it. `MARTIN_VP_NC` names a local NetCDF file of it, with the variables `depth` (km), `latitude`, `longitude` and
`vp` (km/s) on a regular grid. `run_all.sh` makes this version only when the variable is set. Without it,
Fig. 5 is drawn on Table 2 of Koulakov et al. (2010), the one dimensional model of the relocation.
