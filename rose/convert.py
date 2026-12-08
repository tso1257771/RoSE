"""Convert native ROMPLUS-derived yearly HDF5 files into the RoSE SeisBench dataset.

Source files (written by the dataset build, which is not part of this package):
    {YEAR}_{TAG}_counts.h5      raw counts, integer-equivalent float32
    {YEAR}_{TAG}_physical.h5    counts / instrument sensitivity (m/s or m/s^2)

Each event is a top-level HDF5 group with attributes (catalog row) and a
`waveforms` subgroup holding one group per (NET.STA.LOC.BAND) station, with
E/N/Z float32 datasets aligned to a common reference start time at 100 Hz.

The converter writes a SeisBench *chunked* dataset:
    <out_dir>/chunks
    <out_dir>/metadata{YEAR}.csv
    <out_dir>/waveforms{YEAR}.hdf5

One SeisBench trace = one (event, station) tuple, components stacked as ZNE
with shape (3, npts).
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterable
from typing import Any

import h5py
import numpy as np
import pandas as pd
import seisbench.data as sbd

from rose.qc import format_snr_db, label_snr_db

logger = logging.getLogger("rose.convert")

COMPONENT_ORDER = "ZNE"  # canonical SeisBench order; on-disk components stacked Z,N,E
# The event table of the data record, which supplies the released magnitudes.
# It is not part of the package: put it under data/ of the checkout or pass catalog_csv.
DEFAULT_CATALOG_CSV = Path(__file__).resolve().parent.parent / "data" / "Enhanced_ROMPLUS_catalog.csv"
# The checkout layout first, then a copy placed in rose/data/.
CATALOG_SEARCH_PATHS = (
    DEFAULT_CATALOG_CSV,
    Path(__file__).resolve().parent / "data" / "Enhanced_ROMPLUS_catalog.csv",
)
TARGET_SAMPLING_RATE_HZ = 100.0


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return value


def _attr(source: Any, key: str, default: Any = None) -> Any:
    """Read an attribute from either an h5py object or a plain attrs dict."""
    if hasattr(source, "attrs"):
        attrs = source.attrs
    else:
        attrs = source
    if key not in attrs:
        return default
    val = _decode(attrs[key])
    if isinstance(val, str) and val.lower() in ("nan", "none", ""):
        return default
    return val


def _float(value: Any, default: float = np.nan) -> float:
    if value is None:
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f


def _int(value: Any, default: int = -1) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _bool(value: Any) -> bool:
    """A flag attribute. Text is read by its meaning, so the text "False" is False."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    return bool(value)


def _time_text(value: Any) -> Any:
    """A time in the release format (data version 8): ISO 8601 with ``T``, UTC, no zone letter."""
    if not isinstance(value, str):
        return value
    text = value.strip().replace(" ", "T", 1)
    return text[:-1] if text.endswith("Z") else text


# The NIEP bulletin origin was named ROMPLUS in the source attribute up to data version 7.
SOURCE_VALUES = {"ROMPLUS": "bulletin"}


def _pick_sample(value: Any) -> float:
    """Sample index of a pick as float; NaN for the -1 "no pick" sentinel.

    Other negative values are kept: they are picks shortly before the trace
    start (``trace_*_in_window`` is False for them).
    """
    sample = _int(value, default=-1)
    return np.nan if sample == -1 else float(sample)


def _split_station_id(station_id: str) -> tuple[str, str, str, str]:
    """Split 'NET.STA.LOC.BAND' (BAND has 2 chars, channel = BAND + comp)."""
    parts = station_id.split(".")
    if len(parts) != 4:
        return station_id, "", "", ""
    return parts[0], parts[1], parts[2], parts[3]


def _stack_components(station_group, npts: int) -> np.ndarray:
    """The Z, N and E components as one (3, npts) array.

    Raises when a component is missing or does not have npts samples, so that no
    station is left out and no component is cut or padded without notice.
    """
    arr = np.zeros((3, npts), dtype=np.float32)
    for i, comp in enumerate(COMPONENT_ORDER):
        if comp not in station_group:
            raise ValueError(f"{station_group.name}: component {comp} is missing")
        data = station_group[comp][:]
        if data.shape[0] != npts:
            raise ValueError(f"{station_group.name}: component {comp} has {data.shape[0]} samples, "
                             f"not {npts}")
        arr[i] = data.astype(np.float32, copy=False)
    return arr


#: Columns of the magnitudes measured in this project. Data version 5 and later
#: have none of them, so they are written only when the catalog has them.
MEASURED_MAGNITUDE_COLUMNS = (
    "source_magnitude_uncertainty",
    "source_mw", "source_mw_sigma", "source_mw_quality", "source_mw_nstations",
    "source_mw_fc_hz",
    "source_ml", "source_ml_nstations", "source_ml_warning",
)


def _build_metadata(
    event_id: str,
    event_attrs: dict,
    station_id: str,
    station_attrs: dict,
    npts: int,
    stations_df: pd.DataFrame | None,
    catalog_df: pd.DataFrame | None = None,
    physical_info: dict | None = None,
) -> dict:
    net, sta, loc, band = _split_station_id(station_id)
    ref_start = _attr(station_attrs, "reference_starttime_utc")

    md = {
        "trace_name": f"{event_id}_{station_id}",
        "trace_start_time": _time_text(ref_start),
        "trace_sampling_rate_hz": TARGET_SAMPLING_RATE_HZ,
        "trace_dt_s": 1.0 / TARGET_SAMPLING_RATE_HZ,
        "trace_npts": int(npts),
        "trace_category": "earthquake_local",
        "trace_component_order": COMPONENT_ORDER,
        "trace_units": "counts",
        # Picks (standard SeisBench names)
        # NaN when there is no pick: SeisBench's labellers treat NaN as "no
        # arrival", whereas -1 would be read as an onset at sample 0.
        "trace_p_arrival_sample": _pick_sample(_attr(station_attrs, "p_arrival_sample")),
        "trace_s_arrival_sample": _pick_sample(_attr(station_attrs, "s_arrival_sample")),
        "trace_p_arrival_time": _attr(station_attrs, "p_arrival_utc"),
        "trace_s_arrival_time": _attr(station_attrs, "s_arrival_utc"),
        "trace_p_status": _attr(station_attrs, "pick_source_p"),
        "trace_s_status": _attr(station_attrs, "pick_source_s"),
        # SNR of the label on the written trace (rose.qc.label_snr_db), filled by
        # convert_year once the components are stacked. The SNR that the build
        # compared when it chose a pick time was computed on the RED-PAN input
        # slice, which the release does not contain, so it is not released.
        "trace_p_snr_db": np.nan,
        "trace_s_snr_db": np.nan,
        "trace_p_in_window": _bool(_attr(station_attrs, "p_arrival_in_trace", False)),
        "trace_s_in_window": _bool(_attr(station_attrs, "s_arrival_in_trace", False)),
        # Pick provenance / extras (full superset of native attrs)
        "trace_p_residual_s": _float(_attr(station_attrs, "p_TRes")),
        "trace_s_residual_s": _float(_attr(station_attrs, "s_TRes")),
        "trace_p_theoretical_time": _attr(station_attrs, "p_theo_arrival"),
        "trace_s_theoretical_time": _attr(station_attrs, "s_theo_arrival"),
        "trace_p_manual_time": _attr(station_attrs, "p_manual_arrival"),
        "trace_s_manual_time": _attr(station_attrs, "s_manual_arrival"),
        # Path
        "path_back_azimuth_deg": _float(_attr(station_attrs, "back_azimuth")),
        "path_ep_distance_km": _float(_attr(station_attrs, "epi_dist")),
        "path_hyp_distance_km": _float(_attr(station_attrs, "hyp_dist")),
        # Station
        "station_network_code": net,
        "station_code": sta,
        "station_location_code": loc,
        "station_channel": band,
        # Source (relocated)
        "source_id": str(event_id),
        "source_origin_time": _time_text(_attr(event_attrs, "time")),
        "source_latitude_deg": _float(_attr(event_attrs, "latitude")),
        "source_longitude_deg": _float(_attr(event_attrs, "longitude")),
        "source_depth_km": _float(_attr(event_attrs, "depth")),
        # Magnitudes are filled from the released catalog below. Where the
        # catalog has measured magnitudes (data versions 2 to 4), Mw is the
        # preferred scale and ML is used only where no Mw could be measured.
        # Otherwise the preferred magnitude is the ROMPLUS ML, or the NIEP
        # bulletin ML where ROMPLUS gives none.
        "source_magnitude": np.nan,
        "source_magnitude_type": "",
        "source_magnitude_author": "",
        "source_magnitude_uncertainty": np.nan,
        "source_mw": np.nan,
        "source_mw_sigma": np.nan,
        "source_mw_quality": "",
        "source_mw_nstations": -1,
        "source_mw_fc_hz": np.nan,
        "source_ml": np.nan,
        "source_ml_nstations": -1,
        "source_ml_warning": -1,
        "source_ml_romplus": np.nan,
        "source_mw_romplus": np.nan,
        "source_ml_niep": np.nan,
        "source_mw_niep": np.nan,
        "source_catalog": SOURCE_VALUES.get(_attr(event_attrs, "source"), _attr(event_attrs, "source")),
        "source_gap_deg": _float(_attr(event_attrs, "gap")),
        "source_tres_mae_s": _float(_attr(event_attrs, "TRes_MAE")),
        # Median absolute residual: TRes_MedAE from data version 8, TRes_MAD before.
        "source_tres_medae_s": _float(_attr(event_attrs, "TRes_MedAE", _attr(event_attrs, "TRes_MAD"))),
        "source_nsta": _int(_attr(event_attrs, "Nsta"), default=None),
        "source_npha": _int(_attr(event_attrs, "Npha"), default=None),
        # Original (pre-relocation) ROMPLUS solution
        "source_origin_time_raw": _time_text(_attr(event_attrs, "raw_time")),
        "source_latitude_raw_deg": _float(_attr(event_attrs, "raw_lat")),
        "source_longitude_raw_deg": _float(_attr(event_attrs, "raw_lon")),
        "source_depth_raw_km": _float(_attr(event_attrs, "raw_depth")),
        # Station enrichment is filled below when stations_df is available;
        # always emit the columns so downstream consumers can rely on them.
        "station_latitude_deg": np.nan,
        "station_longitude_deg": np.nan,
        "station_elevation_m": np.nan,
        "station_region": "",
    }

    if stations_df is not None and sta in stations_df.index:
        srow = stations_df.loc[sta]
        md["station_latitude_deg"] = _float(srow.get("latitude"))
        md["station_longitude_deg"] = _float(srow.get("longitude"))
        md["station_elevation_m"] = _float(srow.get("elevation_m"))
        region = srow.get("region")
        md["station_region"] = "" if region is None or pd.isna(region) else str(region)

    measured = catalog_df is None or "Mw" in catalog_df.columns or "ML" in catalog_df.columns
    niep = catalog_df is not None and "ML_NIEP" in catalog_df.columns
    niep_mw = catalog_df is not None and "Mw_NIEP" in catalog_df.columns
    if catalog_df is not None and str(event_id) in catalog_df.index:
        crow = catalog_df.loc[str(event_id)]
        mw = _float(crow.get("Mw"))
        ml = _float(crow.get("ML"))
        md["source_mw"] = mw
        md["source_mw_sigma"] = _float(crow.get("Mw_sigma"))
        quality = crow.get("Mw_quality")
        md["source_mw_quality"] = "" if pd.isna(quality) else str(quality)
        md["source_mw_nstations"] = _int(crow.get("Mw_nstations"), default=-1)
        md["source_mw_fc_hz"] = _float(crow.get("Mw_fc_Hz"))
        md["source_ml"] = ml
        md["source_ml_nstations"] = _int(crow.get("ML_nstations"), default=-1)
        md["source_ml_warning"] = _int(crow.get("ML_warning"), default=-1)
        md["source_ml_romplus"] = _float(crow.get("ML_ROMPLUS"))
        md["source_mw_romplus"] = _float(crow.get("Mw_ROMPLUS"))
        md["source_ml_niep"] = _float(crow.get("ML_NIEP"))
        md["source_mw_niep"] = _float(crow.get("Mw_NIEP"))
        # Preferred magnitude: Mw where measured, otherwise ML. The type field
        # always names the scale actually stored in source_magnitude.
        if not np.isnan(mw):
            md["source_magnitude"] = mw
            md["source_magnitude_type"] = "mw"
            md["source_magnitude_uncertainty"] = md["source_mw_sigma"]
        elif not np.isnan(ml):
            md["source_magnitude"] = ml
            md["source_magnitude_type"] = "ml"
        elif not measured:
            for col, author in (("source_ml_romplus", "ROMPLUS"), ("source_ml_niep", "NIEP")):
                if not np.isnan(md[col]):
                    md["source_magnitude"] = md[col]
                    md["source_magnitude_type"] = "ml"
                    md["source_magnitude_author"] = author
                    break
    if not measured:
        for col in MEASURED_MAGNITUDE_COLUMNS:
            del md[col]
    if not niep:
        del md["source_ml_niep"]
    if not niep_mw:
        del md["source_mw_niep"]

    if physical_info is not None:
        md["trace_status_physical"] = physical_info.get("status_physical", "unknown")
        md["trace_missing_response_components"] = physical_info.get(
            "missing_response_components", ""
        )
        md["trace_unit_physical"] = physical_info.get("unit", "")
        sens = physical_info.get("sensitivity", {})
        for comp in COMPONENT_ORDER:
            md[f"trace_sensitivity_{comp.lower()}"] = _float(
                sens.get(comp), default=np.nan
            )

    return md


def _load_physical_index(physical_h5: str | Path | None) -> dict | None:
    """Index sensitivity values per (event_id, station_id) from the physical HDF5.

    Returns a dict keyed by (event_id, station_id) with:
        status_physical, missing_response_components, unit,
        sensitivity = {"E": float, "N": float, "Z": float}
    """
    if not physical_h5:
        return None
    if not os.path.exists(physical_h5):
        raise FileNotFoundError(f"physical HDF5 not found: {physical_h5}")
    index: dict = {}
    with h5py.File(physical_h5, "r") as h5:
        for event_id in h5.keys():
            ev = h5[event_id]
            if "waveforms" not in ev:
                continue
            for station_id, sg in ev["waveforms"].items():
                entry = {
                    "status_physical": _attr(sg, "status_physical", "unknown"),
                    "missing_response_components": _attr(
                        sg, "missing_response_components", ""
                    ),
                    "sensitivity": {},
                    "unit": "",
                }
                for comp in COMPONENT_ORDER:
                    if comp not in sg:
                        continue
                    ds = sg[comp]
                    sens = _attr(ds, "sensitivity_value")
                    if sens is not None:
                        entry["sensitivity"][comp] = float(sens)
                    if not entry["unit"]:
                        unit = _attr(ds, "units")
                        if unit and unit != "counts":
                            entry["unit"] = str(unit)
                index[(event_id, station_id)] = entry
    return index


def _load_stations_df(stations_csv: str | Path | None) -> pd.DataFrame | None:
    if not stations_csv:
        return None
    if not os.path.exists(stations_csv):
        raise FileNotFoundError(f"station CSV not found: {stations_csv}")
    df = pd.read_csv(stations_csv)
    dups = df.loc[df["station"].duplicated(), "station"].unique()
    if len(dups):
        raise ValueError(f"{stations_csv} lists station codes more than once: {list(dups[:5])}. "
                         "Each code must have one row, otherwise its position is ambiguous.")
    # Normalize a column name for elevation in meters (csv stores km).
    if "elevation" in df.columns and "elevation_m" not in df.columns:
        df["elevation_m"] = pd.to_numeric(df["elevation"], errors="coerce") * 1000.0
    return df.set_index("station")


def _load_catalog_df(catalog_csv: str | Path | None) -> pd.DataFrame:
    """Index the released event catalog by ``event_index`` for magnitude lookup.

    Raises rather than warning when the catalog is absent: a RoSE dataset with
    no magnitudes is not a valid release artifact, and a warning is too easy to
    miss in a long conversion log.
    """
    if catalog_csv:
        path = Path(catalog_csv)
    else:
        path = next((p for p in CATALOG_SEARCH_PATHS if p.exists()),
                    DEFAULT_CATALOG_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"Event catalog not found at {path}. It supplies the released "
            "magnitudes. Pass --catalog-csv / catalog_csv=... to point at "
            "data/Enhanced_ROMPLUS_catalog.csv."
        )
    df = pd.read_csv(path, dtype={"event_index": str})
    if df["event_index"].duplicated().any():
        dups = df.loc[df["event_index"].duplicated(), "event_index"].unique()[:5]
        raise ValueError(
            f"Duplicate event_index in {path}: {list(dups)}. Each event must "
            "appear once, otherwise magnitude lookup is ambiguous."
        )
    return df.set_index("event_index")


def _check_catalog_coverage(event_ids, catalog_df, chunk_label, max_missing=0.01):
    """Fail loudly when the catalog does not cover the events being converted.

    Without this, a catalog that matches no events produces a complete dataset
    whose magnitude columns are silently empty.
    """
    ids = [str(e) for e in event_ids]
    if not ids:
        return
    missing = [e for e in ids if e not in catalog_df.index]
    if not missing:
        return
    frac = len(missing) / len(ids)
    msg = (f"chunk {chunk_label}: {len(missing)}/{len(ids)} events "
           f"({frac:.1%}) are absent from the event catalog, so they will "
           f"carry no magnitude. First: {missing[:5]}")
    if frac > max_missing:
        raise ValueError(msg)
    logger.warning(msg)


@contextmanager
def _removed_on_error(*paths: Path):
    """Remove the files ``paths`` when the block fails, then let the error pass."""
    try:
        yield
    except BaseException:
        for path in paths:
            path.unlink(missing_ok=True)
        raise


def convert_year(
    src_h5: str | Path,
    out_dir: str | Path,
    chunk_label: str,
    units: str = "counts",
    stations_csv: str | Path | None = None,
    catalog_csv: str | Path | None = None,
    physical_h5: str | Path | None = None,
    bucket_size: int = 1024,
    overwrite: bool = False,
) -> int:
    """Convert one yearly source HDF5 into a SeisBench chunk and list it in ``out_dir/chunks``.

    :param src_h5: Path to source ROMPLUS HDF5 (counts).
    :param out_dir: Target SeisBench dataset directory.
    :param chunk_label: Chunk name (e.g. "2014").
    :param units: Waveform units stored on disk; always "counts" for the
        published format. Physical units are derived per-trace via the
        ``trace_sensitivity_{e,n,z}`` columns.
    :param stations_csv: Optional station CSV for lat/lon/elev enrichment.
    :param catalog_csv: Optional event catalog CSV supplying the released
        magnitudes. Defaults to the catalog shipped with this repository.
    :param physical_h5: Optional companion ``*_physical.h5`` to harvest
        per-component sensitivity values and response status.
    :param bucket_size: Bucket size for the SeisBench writer.
    :param overwrite: Overwrite existing chunk files.
    :return: Number of traces written.
    """
    out_dir = Path(out_dir)
    metadata_path = out_dir / f"metadata{chunk_label}.csv"
    waveforms_path = out_dir / f"waveforms{chunk_label}.hdf5"
    if (metadata_path.exists() or waveforms_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Chunk already exists (use overwrite=True): {metadata_path}"
        )

    # All inputs are checked and loaded before anything is written. The chunk is
    # written under temporary names and renamed only when it is complete, so a
    # run that fails while reading or writing leaves no partial file and an
    # existing chunk as it was.
    if not Path(src_h5).is_file():
        raise FileNotFoundError(f"source HDF5 not found: {src_h5}")
    stations_df = _load_stations_df(stations_csv)
    catalog_df = _load_catalog_df(catalog_csv)
    physical_index = _load_physical_index(physical_h5)
    if physical_h5:
        logger.info(
            "Loaded sensitivity index from %s (%d entries)",
            physical_h5,
            0 if physical_index is None else len(physical_index),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_metadata = metadata_path.with_name(metadata_path.name + ".partial")
    tmp_waveforms = waveforms_path.with_name(waveforms_path.name + ".partial")
    n_traces = 0
    with _removed_on_error(tmp_metadata, tmp_waveforms), \
            sbd.WaveformDataWriter(tmp_metadata, tmp_waveforms) as writer:
        writer.data_format = {
            "dimension_order": "CW",
            "component_order": COMPONENT_ORDER,
            "sampling_rate": TARGET_SAMPLING_RATE_HZ,
            "measurement": units,
            "unit": units,
            "instrument_response": "raw",
        }
        writer.bucket_size = bucket_size

        with h5py.File(src_h5, "r") as h5:
            _check_catalog_coverage(h5.keys(), catalog_df, chunk_label)
            for event_id in h5.keys():
                ev_group = h5[event_id]
                if "waveforms" not in ev_group:
                    continue
                wf_group = ev_group["waveforms"]
                event_attrs = dict(ev_group.attrs)

                for station_id in wf_group.keys():
                    sta_group = wf_group[station_id]
                    npts = _int(_attr(sta_group, "npts"), default=0)
                    if npts <= 0 and "Z" in sta_group:
                        npts = int(sta_group["Z"].shape[0])
                    arr = _stack_components(sta_group, npts)
                    phys_info = (
                        physical_index.get((event_id, station_id))
                        if physical_index is not None
                        else None
                    )
                    md = _build_metadata(
                        event_id=event_id,
                        event_attrs=event_attrs,
                        station_id=station_id,
                        station_attrs=dict(sta_group.attrs),
                        npts=npts,
                        stations_df=stations_df,
                        catalog_df=catalog_df,
                        physical_info=phys_info,
                    )
                    md["trace_chunk"] = chunk_label
                    for phase in "ps":
                        sample = md[f"trace_{phase}_arrival_sample"]
                        if md[f"trace_{phase}_in_window"] and not np.isnan(sample):
                            snr = label_snr_db(arr, int(sample), sampling_rate=TARGET_SAMPLING_RATE_HZ)
                            text = format_snr_db(snr["snr_db"])
                            md[f"trace_{phase}_snr_db"] = float(text) if text else np.nan
                    writer.add_trace(md, arr)
                    n_traces += 1
    if n_traces == 0:
        raise ValueError(f"{src_h5}: no station with waveforms, so there is no chunk to write")
    os.replace(tmp_metadata, metadata_path)
    os.replace(tmp_waveforms, waveforms_path)
    _update_chunks_file(out_dir, chunk_label)

    logger.info("Wrote %d traces -> %s", n_traces, waveforms_path)
    return n_traces


def _update_chunks_file(out_dir: Path, chunk_label: str):
    chunks_file = out_dir / "chunks"
    existing: list[str] = []
    if chunks_file.exists():
        existing = [
            line.strip()
            for line in chunks_file.read_text().splitlines()
            if line.strip()
        ]
    if chunk_label not in existing:
        existing.append(chunk_label)
        chunks_file.write_text("\n".join(sorted(existing)) + "\n")


def convert_all(
    src_dir: str,
    out_dir: str,
    tag: str = "ROMPLUS",
    years: Iterable[int] | None = None,
    stations_csv: str | Path | None = None,
    catalog_csv: str | Path | None = None,
    include_physical: bool = True,
    bucket_size: int = 1024,
    overwrite: bool = False,
) -> int:
    """Convert all yearly ROMPLUS HDF5 files in `src_dir` into one SeisBench dataset.

    Always reads the ``*_counts.h5`` files for waveforms. If
    ``include_physical=True`` (default) also reads the matching
    ``*_physical.h5`` to harvest per-component sensitivity values, so
    physical units (M/S, M/S**2) can be derived from the counts on the fly.

    :return: Total number of traces written across all chunks.
    """
    src_dir_p = Path(src_dir)
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    counts_suffix = f"_{tag}_counts.h5"
    physical_suffix = f"_{tag}_physical.h5"

    counts_available = {}
    physical_available = {}
    for path in sorted(src_dir_p.glob(f"*{counts_suffix}")):
        year = int(path.name.split("_", 1)[0])
        counts_available[year] = path
    if include_physical:
        for path in sorted(src_dir_p.glob(f"*{physical_suffix}")):
            year = int(path.name.split("_", 1)[0])
            physical_available[year] = path

    if not counts_available:
        raise FileNotFoundError(f"No files matching *{counts_suffix} in {src_dir}")

    years = list(years) if years is not None else []
    selected_years = sorted(years) if years else sorted(counts_available.keys())

    total = 0
    for year in selected_years:
        if year not in counts_available:
            logger.warning("Year %s not found in %s, skip", year, src_dir)
            continue
        chunk_label = str(year)
        phys_path = (
            str(physical_available[year]) if year in physical_available else None
        )
        n = convert_year(
            src_h5=str(counts_available[year]),
            out_dir=str(out_dir_p),
            chunk_label=chunk_label,
            units="counts",
            stations_csv=stations_csv,
            catalog_csv=catalog_csv,
            physical_h5=phys_path,
            bucket_size=bucket_size,
            overwrite=overwrite,
        )
        total += n
    return total


def _parse_args():
    import argparse

    p = argparse.ArgumentParser(description="Convert ROMPLUS HDF5 to SeisBench.")
    p.add_argument("--src-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--no-physical",
        action="store_true",
        help="Skip ingesting *_physical.h5 sensitivity values.",
    )
    p.add_argument("--tag", default="ROMPLUS")
    p.add_argument(
        "--years",
        default="",
        help="Optional comma list, e.g. '2014,2015,2018-2020'.",
    )
    p.add_argument("--stations-csv", default="")
    p.add_argument(
        "--catalog-csv",
        default="",
        help="Event catalog CSV supplying the released magnitudes "
             "(default: data/Enhanced_ROMPLUS_catalog.csv).",
    )
    p.add_argument("--bucket-size", type=int, default=1024)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def _expand_years(spec: str) -> list[int] | None:
    if not spec:
        return None
    out: set[int] = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            if "-" in chunk:
                a, b = chunk.split("-", 1)
                span = range(int(a), int(b) + 1)
                if not span:   # a reversed range such as 2020-2018
                    raise ValueError(chunk)
                out.update(span)
            else:
                out.add(int(chunk))
        except ValueError as e:
            raise ValueError(f"invalid year token {chunk!r} in --years={spec!r}") from e
    return sorted(out)


def main():
    args = _parse_args()
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    n = convert_all(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        tag=args.tag,
        years=_expand_years(args.years),
        stations_csv=args.stations_csv or None,
        catalog_csv=args.catalog_csv or None,
        include_physical=not args.no_physical,
        bucket_size=args.bucket_size,
        overwrite=args.overwrite,
    )
    logger.info("Done. Total traces written: %d", n)


if __name__ == "__main__":
    main()
