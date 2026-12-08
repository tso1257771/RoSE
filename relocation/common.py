"""Paths, frame and readers shared by the relocation scripts.

Inputs (read only):
  ROSE_RELEASE   the unpacked RoSE data record: Enhanced_ROMPLUS_catalog.csv, Enhanced_ROMPLUS_picks.csv
                 and rose/metadata*.csv (default: data/ of this checkout)
  this folder    koulakov2010_table2.csv, sites.txt, stations_extra.csv
Outputs:
  ROSE_RELOCATION_OUT      default outputs/relocation/ of this checkout: the product files at the top, the
                           intermediate files in work/
  ROSE_RELOCATION_TABLES   the travel-time tables (7.3 GB; default work/tables). A local drive is best:
                           ADLoc reads them for every event.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# adloc's RANSAC clones the estimator for every event (sklearn.base.clone), and the clone deep-copies the
# travel-time tables twice: 15.5 GB per event and worker for the 7.3 GB tables of 203 sites. The tables
# are read-only memory maps (np.load mmap_mode "r"), so a deep copy may share the map; the numbers are
# the same. The ADLoc workers import this module again when they start, so they get the change too.
if os.environ.get("ROSE_RELOCATION_NO_SHARE") != "1":
    def _share_readonly_memmap(self, memo):
        return self if not self.flags.writeable else np.ndarray.__deepcopy__(self, memo)

    np.memmap.__deepcopy__ = _share_readonly_memmap

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RELEASE = Path(os.environ.get("ROSE_RELEASE", REPO / "data"))
OUT = Path(os.environ.get("ROSE_RELOCATION_OUT", REPO / "outputs" / "relocation"))
WORK = OUT / "work"
TABLES = Path(os.environ.get("ROSE_RELOCATION_TABLES", WORK / "tables"))

CATALOG = RELEASE / "Enhanced_ROMPLUS_catalog.csv"
PICKS = RELEASE / "Enhanced_ROMPLUS_picks.csv"
KOULAKOV = HERE / "koulakov2010_table2.csv"
SITES_LIST = HERE / "sites.txt"
STATIONS_EXTRA = HERE / "stations_extra.csv"

# Frame: azimuthal equidistant, centred on 45.5 N, 26.25 E.
LAT0, LON0 = 45.5, 26.25
# The box searched and gridded: holds every bulletin origin of the catalogue with margin.
BOX = {"lon": (20.0, 30.5), "lat": (42.5, 48.7), "depth_km": (-3.0, 198.0)}
H_KM = 3.0
# Sites with picks inside the box but left out: ADCR (2 picks).
SITES_LEFT_OUT = ("ADCR",)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def region(h_km: float = H_KM):
    """The QuakeConsensus Region of the box."""
    from quakeconsensus.pipeline.region import Region

    return Region(lon=BOX["lon"], lat=BOX["lat"], depth_km=BOX["depth_km"], lat0=LAT0, lon0=LON0, h_km=h_km)


def grid_axes(reg, h_km: float = H_KM, margin: int = 2):
    """Grid nodes (km): x, y over the region's extent with ``margin`` cells beyond (as
    quakeconsensus velocity3d.grid_from_nodes); z from depth_km[0] to depth_km[1]."""
    xlim, ylim = reg.extent_km()
    x = np.arange(xlim[0] - margin * h_km, xlim[1] + margin * h_km + h_km / 2, h_km)
    y = np.arange(ylim[0] - margin * h_km, ylim[1] + margin * h_km + h_km / 2, h_km)
    z = np.arange(reg.depth_km[0], reg.depth_km[1] + h_km / 2, h_km)
    return x, y, z


def read_koulakov() -> pd.DataFrame:
    """Table 2 of Koulakov et al. (2010): depth (km), vp, vs (km/s)."""
    k = pd.read_csv(KOULAKOV, comment="#")
    k.columns = ["depth", "vp", "vs"]
    return k


def rose_folder(release: Path) -> Path:
    """Folder of chunks, metadata and waveform files: release/rose where it exists, else the release folder itself
    (the data record gives all files in one folder)."""
    return release / "rose" if (release / "rose" / "chunks").is_file() else release


def release_stations() -> pd.DataFrame:
    """Station code, latitude, longitude and elevation (m) from the earthquake metadata of the release
    (metadata{chunk}.csv). Each code has one position there."""
    files = sorted(rose_folder(RELEASE).glob("metadata[0-9]*.csv"))
    assert files, f"no metadata*.csv under {RELEASE}"
    cols = ["station_code", "station_latitude_deg", "station_longitude_deg", "station_elevation_m"]
    s = pd.concat([pd.read_csv(f, usecols=cols) for f in files]).drop_duplicates()
    assert s["station_code"].is_unique, "a station code has more than one position"
    return pd.DataFrame({"station": s["station_code"].astype(str).to_numpy(),
                         "latitude": s["station_latitude_deg"].astype(float).to_numpy(),
                         "longitude": s["station_longitude_deg"].astype(float).to_numpy(),
                         "elevation": s["station_elevation_m"].astype(float).to_numpy()})


def stations_in_grid(stations: pd.DataFrame, reg, h_km: float = H_KM) -> pd.Series:
    """True for stations inside the grid (ADLoc needs every site inside)."""
    x, y, z = grid_axes(reg, h_km)
    sx, sy = reg.proj()(stations["longitude"].to_numpy(), stations["latitude"].to_numpy())
    sz = -stations["elevation"].to_numpy(float) / 1000.0
    return pd.Series((sx >= x[0]) & (sx <= x[-1]) & (sy >= y[0]) & (sy <= y[-1])
                     & (sz >= z[0]) & (sz <= z[-1]), index=stations.index)


def epoch(values) -> np.ndarray:
    """Epoch seconds of ISO times without zone (UTC)."""
    t = pd.to_datetime(pd.Series(values), format="ISO8601")
    return ((t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(float)


def iso(t) -> pd.Index:
    """ISO times (ms) of epoch seconds."""
    return pd.to_datetime(np.asarray(t, float), unit="s").strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3]


def load_picks() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Release picks as event_id, station, phase (P/S), time (epoch s of final_arrival), pick_source.

    The site is the ``station`` code. Rows whose code differs from the STA of their stream
    (station_id NET.STA.LOC.BAND: TIR on GE.TIRR, BUC/BUC1, SCHL/SCHLR) have no unambiguous site and
    are dropped; they are returned as the second frame.
    """
    p = pd.read_csv(PICKS, usecols=["event_index", "station_id", "station", "phase_hint", "final_arrival",
                                    "pick_source"], dtype=str)
    sta = p["station_id"].str.split(".").str[1]
    alias = p["station"] != sta
    out = pd.DataFrame({"event_id": p["event_index"], "station": p["station"],
                        "phase": p["phase_hint"].str.upper(), "time": epoch(p["final_arrival"]),
                        "pick_source": p["pick_source"], "station_id": p["station_id"]})
    kept, dropped = out[~alias].reset_index(drop=True), out[alias].reset_index(drop=True)
    dup = kept.duplicated(["event_id", "station", "phase"], keep=False)
    assert not dup.any(), f"{dup.sum()} picks share event, station and phase"
    assert kept["phase"].isin(["P", "S"]).all()
    return kept, dropped


def load_catalog() -> pd.DataFrame:
    return pd.read_csv(CATALOG, dtype={"event_index": str})


def seeds_raw(cat: pd.DataFrame) -> pd.DataFrame:
    """The bulletin origin of every event (raw_*). ADLoc starts from its epicentre and origin time, at
    5 km depth."""
    return pd.DataFrame({"event_id": cat["event_index"].astype(str), "time": epoch(cat["raw_time"]),
                         "latitude": cat["raw_lat"].astype(float), "longitude": cat["raw_lon"].astype(float),
                         "depth": cat["raw_depth"].astype(float)})


def table_fingerprint(tt) -> str:
    """SHA-1 of a strided sample of the tables (phase, site, x every 7, y every 7, z every 5)."""
    return hashlib.sha1(np.ascontiguousarray(tt[:, :, ::7, ::7, ::5]).tobytes()).hexdigest()


def locator(ncpu: int = 1):
    """quakeconsensus ADLoc3D on the tables of 03_tables.py, checked against their fingerprint.

    ADLoc3D builds its own tables when its cache is missing; the check stops that, so a location always
    uses the PyKonal tables. Returns the locator and the fingerprint.
    """
    from quakeconsensus.pipeline.adloc import ADLoc3D

    sites = pd.read_csv(WORK / "sites.csv")
    reg = region()
    npz = WORK / "velocity.npz"
    name = ADLoc3D.table_name(sites, npz, reg)
    fpf = TABLES / "fingerprint.json"
    assert fpf.exists() and (TABLES / name).exists(), "tables missing: run 03_tables.py"
    fp = read_json(fpf)
    assert fp["file"] == name, f"fingerprint is for {fp['file']}, not {name}"
    loc = ADLoc3D(sites, npz, reg, cache_dir=TABLES, ncpu=ncpu)
    assert loc.table_path == TABLES / name
    assert table_fingerprint(loc.eikonal["tt"]) == fp["sha1_strided"], "tables changed"
    return loc, fp


class Times:
    """Travel times (s) from the tables, as ADLoc reads them, for many picks at once."""

    def __init__(self):
        from adloc.eikonal3d import traveltime

        self.loc, self.fingerprint = locator()
        self.index = dict(zip(self.loc.stations["station"].astype(str), self.loc.stations["idx_sta"]))
        self.tt = traveltime

    def __call__(self, lat, lon, dep, station, phase):
        x, y = self.loc.proj(np.asarray(lon, float), np.asarray(lat, float))
        ev = np.c_[x, y, np.asarray(dep, float)]
        ista = np.array([self.index[s] for s in station], int)
        iph = (np.asarray(phase) == "S").astype(int)
        return self.tt(np.arange(len(ev)), ista, iph, ev, None, self.loc.eikonal).astype(float)
