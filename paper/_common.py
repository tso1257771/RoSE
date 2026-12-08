"""Shared paths and helpers of the figure and table scripts of the dataset paper.

The scripts read two things:
  ROSE_RELEASE          the folder of the RoSE data record files (default: data/ of this checkout): the event table
                        Enhanced_ROMPLUS_catalog.csv, the pick table Enhanced_ROMPLUS_picks.csv, the earthquake
                        and noise metadata and the StationXML archive
  ROSE_RESULTS          the benchmark tables (default: phase_picking/results of this toolkit)
Station positions come from the release metadata, and relocation/stations_extra.csv for the two pick
stations without waveforms. fig05_relocate.py draws Table 2 of Koulakov et al. (2010)
(relocation/koulakov2010_table2.csv), and with --vrancea-model martin the P model of Martin et al. (2006)
from a local file named by MARTIN_VP_NC, which is not redistributed here.
Figures go to outputs/paper/ (ROSE_PAPER_OUT).
"""
import os
from pathlib import Path

import matplotlib
import pandas as pd

# ESSD asks for vector figures with the fonts embedded. Type 42 embeds the
# TrueType outlines, which Type 3, the matplotlib default, does not.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RELEASE = Path(os.environ.get("ROSE_RELEASE", REPO / "data"))
# The data record gives all files in one folder. A folder with the tables at the top and chunks, metadata and
# waveform files in a subfolder rose/ works as well.
ROSE_DIR = RELEASE / "rose" if (RELEASE / "rose" / "chunks").is_file() else RELEASE
FIGS = Path(os.environ.get("ROSE_PAPER_OUT", REPO / "outputs" / "paper"))

CATALOG_CSV = RELEASE / "Enhanced_ROMPLUS_catalog.csv"
PICKS_CSV = RELEASE / "Enhanced_ROMPLUS_picks.csv"
STATIONXML_ZIP = RELEASE / "rose_stationxml.zip"
STATIONS_EXTRA = REPO / "relocation" / "stations_extra.csv"
KOULAKOV_CSV = REPO / "relocation" / "koulakov2010_table2.csv"
# fig05_relocate.py --vrancea-model martin only: a local NetCDF file of the Martin et al. (2006) P model,
# which is not part of the release or of this toolkit
MARTIN_VP_NC = Path(os.environ["MARTIN_VP_NC"]) if os.environ.get("MARTIN_VP_NC") else None

# benchmark tables of phase_picking/benchmark
RESULTS = Path(os.environ.get("ROSE_RESULTS", REPO / "phase_picking" / "results"))

LON_MIN, LON_MAX = 20.0, 30.0
LAT_MIN, LAT_MAX = 43.0, 49.0


def metadata_files(noise: bool = False) -> list:
    """The yearly earthquake (or noise) metadata files of the release, every chunk."""
    files = sorted(ROSE_DIR.glob("metadatanoise*.csv" if noise else "metadata[0-9]*.csv"))
    assert files, f"no metadata files under {ROSE_DIR}"
    return files


def stations() -> pd.DataFrame:
    """station, latitude, longitude, elevation (km): the release positions of the earthquake metadata, and
    relocation/stations_extra.csv for the pick stations without waveforms."""
    cols = ["station_code", "station_latitude_deg", "station_longitude_deg", "station_elevation_m"]
    s = pd.concat([pd.read_csv(f, usecols=cols) for f in metadata_files()]).drop_duplicates()
    s = pd.DataFrame({"station": s.station_code.astype(str), "latitude": s.station_latitude_deg,
                      "longitude": s.station_longitude_deg, "elevation": s.station_elevation_m / 1000.0})
    x = pd.read_csv(STATIONS_EXTRA, comment="#")
    x["elevation"] = x["elevation"] / 1000.0
    s = pd.concat([s, x], ignore_index=True)
    assert s.station.is_unique
    return s.reset_index(drop=True)


def ensure_fig_dir():
    FIGS.mkdir(parents=True, exist_ok=True)
    return FIGS


def savefig(fig, name, dpi=300, pdf_dpi=None):
    """Save both PNG and PDF of the figure into outputs/paper/."""
    ensure_fig_dir()
    png = FIGS / f"{name}.png"
    pdf = FIGS / f"{name}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    # The PDF is vector, but dense layers are drawn as embedded images, and
    # without a dpi those images come out at matplotlib's default 100.
    # A figure dense enough to overflow the 2 MB ESSD limit can pass a lower pdf_dpi.
    fig.savefig(pdf, dpi=pdf_dpi or dpi, bbox_inches="tight")
    print(f"Saved: {png.name} / {pdf.name}")
    return png, pdf
