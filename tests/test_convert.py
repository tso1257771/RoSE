"""Tests for `rose.convert.convert_year`.

Builds a tiny synthetic native ROMPLUS HDF5 (matching the schema written
by the dataset build) and runs the full converter end-to-end. Then
asserts that:
  - the SeisBench metadata CSV has all documented column groups,
  - per-trace values match the synthetic input,
  - sensitivity / unit / status fields round-trip from the physical HDF5,
  - the ZNE waveform stack is in the correct order on disk,
  - the chunks manifest is updated,
  - a missing pick is written as NaN.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest


def _write_native_counts_h5(path: Path, npts: int = 6000):
    """Write a 2-event, 2-station synthetic native HDF5 (counts file)."""
    with h5py.File(path, "w") as h5:
        for evnum, ev in enumerate(["2099_0000001", "2099_0000002"], start=1):
            g = h5.create_group(ev)
            g.attrs["event_index"] = ev
            g.attrs["time"] = f"2099-01-01T00:00:0{evnum}.000000"
            g.attrs["latitude"] = 45.0 + 0.1 * evnum
            g.attrs["longitude"] = 26.0 + 0.1 * evnum
            g.attrs["depth"] = 80.0 + evnum
            g.attrs["magnitude"] = 3.0 + 0.1 * evnum
            g.attrs["source"] = "hypoDD_3D"
            g.attrs["raw_time"] = f"2099-01-01T00:00:0{evnum}.500000"
            g.attrs["raw_lat"] = 45.0
            g.attrs["raw_lon"] = 26.0
            g.attrs["raw_depth"] = 80.0
            g.attrs["Nsta"] = 6
            g.attrs["Npha"] = 12
            g.attrs["gap"] = 145.0
            g.attrs["TRes_MAE"] = 0.4
            g.attrs["TRes_MAD"] = 0.3

            wf = g.create_group("waveforms")
            for staid, sta in enumerate(["RO.MLR..BH", "RO.BZS..BH"], start=1):
                sg = wf.create_group(sta)
                sg.attrs["reference_starttime_utc"] = (
                    f"2099-01-01T00:00:0{evnum}.000000"
                )
                sg.attrs["status_counts"] = "ok"
                sg.attrs["sampling_rate_hz"] = 100.0
                sg.attrs["npts"] = npts
                sg.attrs["back_azimuth"] = 100.0 * staid
                sg.attrs["epi_dist"] = 50.0 * staid
                sg.attrs["hyp_dist"] = 60.0 * staid
                sg.attrs["p_arrival_sample"] = 1500
                sg.attrs["s_arrival_sample"] = 3000
                sg.attrs["p_arrival_utc"] = (
                    f"2099-01-01T00:00:1{evnum}.000000"
                )
                sg.attrs["s_arrival_utc"] = (
                    f"2099-01-01T00:00:3{evnum}.000000"
                )
                sg.attrs["pick_source_p"] = "manual"
                sg.attrs["pick_source_s"] = "repick"
                sg.attrs["final_snr_p"] = 3.5 + staid
                sg.attrs["final_snr_s"] = 2.8 + staid
                sg.attrs["p_arrival_in_trace"] = True
                sg.attrs["s_arrival_in_trace"] = True
                sg.attrs["p_TRes"] = 0.1
                sg.attrs["s_TRes"] = -0.2
                sg.attrs["p_theo_arrival"] = "2099-01-01T00:00:09.900000"
                sg.attrs["s_theo_arrival"] = "2099-01-01T00:00:30.200000"
                sg.attrs["p_manual_arrival"] = "2099-01-01T00:00:10.000000"
                sg.attrs["s_manual_arrival"] = "2099-01-01T00:00:30.100000"

                # Distinct values per component to verify ZNE stacking
                sg.create_dataset(
                    "Z", data=(np.ones(npts) * (staid * 10 + 1)).astype(np.float32)
                )
                sg.create_dataset(
                    "N", data=(np.ones(npts) * (staid * 10 + 2)).astype(np.float32)
                )
                sg.create_dataset(
                    "E", data=(np.ones(npts) * (staid * 10 + 3)).astype(np.float32)
                )


def _write_physical_h5(path: Path, npts: int = 6000):
    """Companion *_physical.h5 carrying per-component sensitivities."""
    with h5py.File(path, "w") as h5:
        for ev in ["2099_0000001", "2099_0000002"]:
            g = h5.create_group(ev)
            wf = g.create_group("waveforms")
            for sta in ["RO.MLR..BH", "RO.BZS..BH"]:
                sg = wf.create_group(sta)
                sg.attrs["status_physical"] = "ok"
                sg.attrs["missing_response_components"] = ""
                for comp in ("Z", "N", "E"):
                    ds = sg.create_dataset(
                        comp, data=np.zeros(npts, dtype=np.float32)
                    )
                    ds.attrs["sensitivity_value"] = 1.5e8
                    ds.attrs["units"] = "M/S"


def _write_catalog_csv(path: Path):
    """Minimal released-catalog stub: event 1 has Mw, event 2 has ML only."""
    pd.DataFrame(
        [
            {"event_index": "2099_0000001", "Mw": 4.37, "Mw_sigma": 0.12,
             "Mw_quality": "A", "Mw_nstations": 7, "Mw_fc_Hz": 4.2,
             "ML": 2.4, "ML_nstations": 5, "ML_warning": 0,
             "ML_ROMPLUS": 2.5, "Mw_ROMPLUS": 2.7},
            {"event_index": "2099_0000002", "Mw": None, "Mw_sigma": None,
             "Mw_quality": None, "Mw_nstations": None, "Mw_fc_Hz": None,
             "ML": 1.8, "ML_nstations": 4, "ML_warning": 1,
             "ML_ROMPLUS": 1.9, "Mw_ROMPLUS": 2.0},
            # Neither scale measured: such an event must come out with an
            # empty type rather than a magnitude on a guessed scale.
            {"event_index": "2099_0000003", "Mw": None, "Mw_sigma": None,
             "Mw_quality": None, "Mw_nstations": None, "Mw_fc_Hz": None,
             "ML": None, "ML_nstations": None, "ML_warning": None,
             "ML_ROMPLUS": None, "Mw_ROMPLUS": None},
        ]
    ).to_csv(path, index=False)


@pytest.fixture
def synthetic_year(tmp_path: Path):
    counts = tmp_path / "2099_TEST_counts.h5"
    physical = tmp_path / "2099_TEST_physical.h5"
    catalog = tmp_path / "catalog.csv"
    _write_native_counts_h5(counts)
    _write_physical_h5(physical)
    _write_catalog_csv(catalog)
    out_dir = tmp_path / "rose_out"
    return counts, physical, out_dir, catalog


def test_convert_year_writes_expected_columns_and_values(synthetic_year):
    from rose import convert_year

    counts, physical, out_dir, catalog = synthetic_year
    n = convert_year(
        src_h5=str(counts),
        out_dir=str(out_dir),
        chunk_label="2099",
        physical_h5=str(physical),
        catalog_csv=str(catalog),
        bucket_size=1024,
        overwrite=True,
    )
    assert n == 4  # 2 events × 2 stations

    csv = out_dir / "metadata2099.csv"
    h5 = out_dir / "waveforms2099.hdf5"
    assert csv.exists() and h5.exists()

    df = pd.read_csv(csv)
    assert len(df) == 4

    # Documented column groups must all be present
    expected = {
        # trace identity
        "trace_name", "trace_chunk", "trace_start_time", "trace_npts",
        "trace_sampling_rate_hz", "trace_dt_s",
        "trace_category", "trace_component_order",
        "trace_units",
        # picks
        "trace_p_arrival_sample", "trace_s_arrival_sample",
        "trace_p_arrival_time", "trace_s_arrival_time",
        "trace_p_status", "trace_s_status",
        "trace_p_snr_db", "trace_s_snr_db",
        "trace_p_in_window", "trace_s_in_window",
        "trace_p_residual_s", "trace_s_residual_s",
        "trace_p_theoretical_time", "trace_s_theoretical_time",
        "trace_p_manual_time", "trace_s_manual_time",
        # path
        "path_back_azimuth_deg", "path_ep_distance_km", "path_hyp_distance_km",
        # station
        "station_network_code", "station_code", "station_location_code",
        "station_channel",
        "station_latitude_deg", "station_longitude_deg",
        "station_elevation_m", "station_region",
        # source
        "source_id", "source_origin_time",
        "source_latitude_deg", "source_longitude_deg", "source_depth_km",
        "source_magnitude", "source_magnitude_type", "source_magnitude_author",
        "source_magnitude_uncertainty",
        "source_mw", "source_mw_sigma", "source_mw_quality",
        "source_mw_nstations", "source_mw_fc_hz",
        "source_ml", "source_ml_nstations", "source_ml_warning",
        "source_ml_romplus", "source_mw_romplus",
        "source_catalog",
        "source_gap_deg", "source_tres_mae_s", "source_tres_medae_s",
        "source_nsta", "source_npha",
        "source_origin_time_raw", "source_latitude_raw_deg",
        "source_longitude_raw_deg", "source_depth_raw_km",
        # units / response
        "trace_unit_physical", "trace_status_physical",
        "trace_sensitivity_z", "trace_sensitivity_n", "trace_sensitivity_e",
        "trace_missing_response_components",
    }
    missing = expected - set(df.columns)
    assert not missing, f"missing columns: {sorted(missing)}"
    # Removed or renamed in data version 8
    assert not {"trace_completeness", "source_tres_mad_s"} & set(df.columns)

    # Spot-check values on the first event/station row
    first = df[df["source_id"] == "2099_0000001"].iloc[0]
    assert first["trace_sampling_rate_hz"] == 100.0
    assert first["trace_npts"] == 6000
    assert first["trace_component_order"] == "ZNE"
    assert first["trace_units"] == "counts"
    assert first["station_network_code"] == "RO"
    assert first["source_catalog"] == "hypoDD_3D"
    # Mw is the preferred scale where it was measured, and the type field
    # names the scale actually stored.
    assert first["source_magnitude"] == pytest.approx(4.37)
    assert first["source_magnitude_type"] == "mw"
    assert first["source_magnitude_uncertainty"] == pytest.approx(0.12)
    assert first["source_mw_quality"] == "A"
    assert first["source_ml"] == pytest.approx(2.4)
    assert first["source_ml_romplus"] == pytest.approx(2.5)
    # Event 2 has no Mw, so it falls back to ML and the type says so.
    second = df[df["source_id"] == "2099_0000002"].iloc[0]
    assert second["source_magnitude"] == pytest.approx(1.8)
    assert second["source_magnitude_type"] == "ml"
    assert second["source_ml_warning"] == 1
    assert first["trace_p_status"] == "manual"
    assert first["trace_s_status"] == "repick"
    assert first["trace_unit_physical"] == "M/S"
    assert first["trace_status_physical"] == "ok"
    assert first["trace_sensitivity_z"] == pytest.approx(1.5e8)
    # The synthetic components are constant, so no component counts for the
    # label SNR (runs of equal samples) and the value is empty.
    assert df["trace_p_snr_db"].isna().all() and df["trace_s_snr_db"].isna().all()
    assert first["source_tres_medae_s"] == pytest.approx(0.3)
    assert first["source_nsta"] == 6
    # Times in the release format: T, no zone letter
    assert not df["trace_start_time"].str.endswith("Z").any()
    assert not df["source_origin_time"].str.contains(" ").any()


def test_convert_year_empty_magnitude_type_when_neither_scale(synthetic_year, tmp_path):
    """Events with no Mw and no ML get an empty type, never a guessed scale."""
    from rose import convert_year

    counts, physical, out_dir, _catalog = synthetic_year
    bare = tmp_path / "bare_catalog.csv"
    pd.DataFrame([{"event_index": f"2099_000000{i}", "Mw": None, "Mw_sigma": None,
                   "Mw_quality": None, "Mw_nstations": None, "Mw_fc_Hz": None,
                   "ML": None, "ML_nstations": None, "ML_warning": None,
                   "ML_ROMPLUS": None, "Mw_ROMPLUS": None} for i in (1, 2)]
                 ).to_csv(bare, index=False)

    convert_year(
        src_h5=str(counts),
        out_dir=str(out_dir),
        chunk_label="2099",
        physical_h5=str(physical),
        catalog_csv=str(bare),
        bucket_size=1024,
        overwrite=True,
    )
    df = pd.read_csv(out_dir / "metadata2099.csv")
    assert df["source_magnitude"].isna().all()
    assert (df["source_magnitude_type"].fillna("") == "").all()
    assert (df["source_mw_nstations"] == -1).all()
    assert (df["source_ml_warning"] == -1).all()


def test_convert_year_catalog_without_measured_magnitudes(synthetic_year, tmp_path):
    """A catalog with only the ROMPLUS magnitudes (data version 5) gives the
    ROMPLUS ML as the preferred magnitude and none of the measured columns."""
    from rose import convert_year
    from rose.convert import MEASURED_MAGNITUDE_COLUMNS

    counts, physical, out_dir, _catalog = synthetic_year
    bulletin = tmp_path / "bulletin_catalog.csv"
    pd.DataFrame([{"event_index": "2099_0000001", "ML_ROMPLUS": 2.5, "Mw_ROMPLUS": 2.7},
                  {"event_index": "2099_0000002", "ML_ROMPLUS": None, "Mw_ROMPLUS": None}]
                 ).to_csv(bulletin, index=False)

    convert_year(
        src_h5=str(counts),
        out_dir=str(out_dir),
        chunk_label="2099",
        physical_h5=str(physical),
        catalog_csv=str(bulletin),
        bucket_size=1024,
        overwrite=True,
    )
    df = pd.read_csv(out_dir / "metadata2099.csv")
    assert not set(MEASURED_MAGNITUDE_COLUMNS) & set(df.columns)
    first = df[df["source_id"] == "2099_0000001"].iloc[0]
    assert first["source_magnitude"] == pytest.approx(2.5)
    assert first["source_magnitude_type"] == "ml"
    assert first["source_mw_romplus"] == pytest.approx(2.7)
    assert first["source_magnitude_author"] == "ROMPLUS"
    second = df[df["source_id"] == "2099_0000002"]
    assert second["source_magnitude"].isna().all()
    assert (second["source_magnitude_type"].fillna("") == "").all()
    assert (second["source_magnitude_author"].fillna("") == "").all()
    assert "source_ml_niep" not in df.columns
    assert "source_mw_niep" not in df.columns


def test_convert_year_catalog_with_niep_magnitudes(synthetic_year, tmp_path):
    """Where the catalog has the NIEP ML and Mw, both are written next to the
    ROMPLUS values. The preferred magnitude is the ROMPLUS ML, and the NIEP ML
    only where ROMPLUS gives none."""
    from rose import convert_year

    counts, physical, out_dir, _catalog = synthetic_year
    bulletin = tmp_path / "bulletin_catalog.csv"
    pd.DataFrame([{"event_index": "2099_0000001", "ML_ROMPLUS": 2.5, "Mw_ROMPLUS": 2.7,
                   "ML_NIEP": 2.4, "Mw_NIEP": 3.1},
                  {"event_index": "2099_0000002", "ML_ROMPLUS": None, "Mw_ROMPLUS": None,
                   "ML_NIEP": 0.8, "Mw_NIEP": None}]).to_csv(bulletin, index=False)

    convert_year(
        src_h5=str(counts),
        out_dir=str(out_dir),
        chunk_label="2099",
        physical_h5=str(physical),
        catalog_csv=str(bulletin),
        bucket_size=1024,
        overwrite=True,
    )
    df = pd.read_csv(out_dir / "metadata2099.csv")
    first = df[df["source_id"] == "2099_0000001"]
    assert (first["source_magnitude"] == 2.5).all()
    assert (first["source_ml_niep"] == 2.4).all()
    assert (first["source_mw_niep"] == 3.1).all()
    second = df[df["source_id"] == "2099_0000002"]
    assert second["source_ml_romplus"].isna().all()
    assert (second["source_ml_niep"] == 0.8).all()
    assert second["source_mw_niep"].isna().all()
    assert (second["source_magnitude"] == 0.8).all()
    assert (second["source_magnitude_type"] == "ml").all()
    assert (second["source_magnitude_author"] == "NIEP").all()
    assert (first["source_magnitude_author"] == "ROMPLUS").all()


def test_convert_year_rejects_missing_catalog(synthetic_year, tmp_path):
    """A dataset without magnitudes is not a valid release, so refuse to build one."""
    from rose import convert_year

    counts, physical, out_dir, _catalog = synthetic_year
    with pytest.raises(FileNotFoundError, match="Event catalog not found"):
        convert_year(
            src_h5=str(counts),
            out_dir=str(out_dir),
            chunk_label="2099",
            physical_h5=str(physical),
            catalog_csv=str(tmp_path / "does_not_exist.csv"),
            bucket_size=1024,
            overwrite=True,
        )


def test_convert_year_rejects_catalog_that_covers_nothing(synthetic_year, tmp_path):
    """A catalog matching no event must fail loudly, not silently drop magnitudes."""
    from rose import convert_year

    counts, physical, out_dir, _catalog = synthetic_year
    wrong = tmp_path / "wrong_catalog.csv"
    pd.DataFrame([{"event_index": "1999_0000001", "Mw": 3.0, "Mw_sigma": 0.1,
                   "Mw_quality": "A", "Mw_nstations": 5, "Mw_fc_Hz": 2.0,
                   "ML": 2.5, "ML_nstations": 4, "ML_warning": 0,
                   "ML_ROMPLUS": 2.6, "Mw_ROMPLUS": 2.9}]).to_csv(wrong, index=False)
    with pytest.raises(ValueError, match="absent from the event catalog"):
        convert_year(
            src_h5=str(counts),
            out_dir=str(out_dir),
            chunk_label="2099",
            physical_h5=str(physical),
            catalog_csv=str(wrong),
            bucket_size=1024,
            overwrite=True,
        )


def test_load_catalog_df_rejects_duplicate_event_index(tmp_path):
    """Duplicate keys would make the magnitude lookup ambiguous."""
    from rose.convert import _load_catalog_df

    dup = tmp_path / "dup.csv"
    pd.DataFrame([{"event_index": "2099_0000001", "Mw": 3.0},
                  {"event_index": "2099_0000001", "Mw": 4.0}]).to_csv(dup, index=False)
    with pytest.raises(ValueError, match="Duplicate event_index"):
        _load_catalog_df(str(dup))


def test_convert_year_zne_component_stacking(synthetic_year):
    """Bucket arrays must be stacked Z, N, E in that row order."""
    from rose import convert_year

    counts, physical, out_dir, _catalog = synthetic_year
    convert_year(
        src_h5=str(counts),
        out_dir=str(out_dir),
        chunk_label="2099",
        physical_h5=str(physical),
        catalog_csv=str(_catalog),
        bucket_size=1024,
        overwrite=True,
    )
    df = pd.read_csv(out_dir / "metadata2099.csv")

    # Pull one trace via the SeisBench-style trace_name ("bucket{i}$row,:3,:N").
    row = df.iloc[0]
    name = row["trace_name"]
    # trace_name format: bucket{i}$row,:C,:W
    bucket_id, slc = name.split("$")
    bucket_id = bucket_id.replace("bucket", "")
    slc = slc.replace('"', "").strip()
    parts = slc.split(",")
    row_idx = int(parts[0])

    with h5py.File(out_dir / "waveforms2099.hdf5", "r") as f:
        bucket = f[f"data/bucket{bucket_id}"][:]
    npts = int(row["trace_npts"])
    trace = bucket[row_idx, :, :npts]

    # The fixture filled Z=11, N=12, E=13 for station 1; verify ZNE order.
    if row["station_code"] == "MLR":
        z_val, n_val, e_val = 11.0, 12.0, 13.0
    else:
        z_val, n_val, e_val = 21.0, 22.0, 23.0
    np.testing.assert_allclose(trace[0], z_val)
    np.testing.assert_allclose(trace[1], n_val)
    np.testing.assert_allclose(trace[2], e_val)


def test_convert_year_emits_chunks_manifest_via_convert_all(tmp_path: Path):
    from rose import convert_all

    src = tmp_path / "src"
    src.mkdir()
    counts = src / "2099_TEST_counts.h5"
    physical = src / "2099_TEST_physical.h5"
    _write_native_counts_h5(counts)
    _write_physical_h5(physical)
    catalog = tmp_path / "catalog.csv"
    _write_catalog_csv(catalog)

    out_dir = tmp_path / "out"
    n = convert_all(
        src_dir=str(src),
        out_dir=str(out_dir),
        tag="TEST",
        catalog_csv=str(catalog),
        include_physical=True,
        bucket_size=1024,
        overwrite=True,
    )
    assert n == 4
    chunks = (out_dir / "chunks").read_text().splitlines()
    assert "2099" in chunks


def test_convert_year_overwrite_guard(synthetic_year):
    """Without overwrite=True the second call must fail loudly."""
    from rose import convert_year

    counts, physical, out_dir, _catalog = synthetic_year
    convert_year(
        src_h5=str(counts),
        out_dir=str(out_dir),
        chunk_label="2099",
        physical_h5=str(physical),
        catalog_csv=str(_catalog),
        bucket_size=1024,
        overwrite=True,
    )
    with pytest.raises(FileExistsError):
        convert_year(
            src_h5=str(counts),
            out_dir=str(out_dir),
            chunk_label="2099",
            physical_h5=str(physical),
            bucket_size=1024,
            overwrite=False,
        )


def test_pick_sample_turns_the_no_pick_sentinel_into_nan():
    from rose.convert import _pick_sample

    assert np.isnan(_pick_sample(-1))
    assert np.isnan(_pick_sample(None))
    assert _pick_sample(1500) == 1500.0
    assert _pick_sample(-25) == -25.0      # a pick just before the trace start is kept


def test_convert_year_writes_nan_for_missing_picks(synthetic_year):
    """-1 and an absent attribute become NaN; a pick before the trace start keeps its value."""
    from rose import convert_year

    counts, physical, out_dir, catalog = synthetic_year
    with h5py.File(counts, "r+") as h5:
        h5["2099_0000001/waveforms/RO.MLR..BH"].attrs["p_arrival_sample"] = -1
        del h5["2099_0000001/waveforms/RO.BZS..BH"].attrs["s_arrival_sample"]
        early = h5["2099_0000002/waveforms/RO.MLR..BH"].attrs
        early["p_arrival_sample"] = -25
        early["p_arrival_in_trace"] = False
    convert_year(
        src_h5=str(counts),
        out_dir=str(out_dir),
        chunk_label="2099",
        physical_h5=str(physical),
        catalog_csv=str(catalog),
        bucket_size=1024,
        overwrite=True,
    )
    df = pd.read_csv(out_dir / "metadata2099.csv").set_index("trace_name_original")
    p, s = df["trace_p_arrival_sample"], df["trace_s_arrival_sample"]
    assert np.isnan(p["2099_0000001_RO.MLR..BH"])
    assert np.isnan(s["2099_0000001_RO.BZS..BH"])
    assert p["2099_0000002_RO.MLR..BH"] == -25.0
    assert not df.loc["2099_0000002_RO.MLR..BH", "trace_p_in_window"]
    assert p["2099_0000002_RO.BZS..BH"] == 1500.0 and s["2099_0000002_RO.BZS..BH"] == 3000.0


def test_time_text_and_source_values():
    """Data version 8 writes times with T and without a zone letter, and names the
    bulletin origin 'bulletin' where the archive attribute says ROMPLUS."""
    from rose.convert import SOURCE_VALUES, _time_text

    assert _time_text("2014-01-01T00:41:55.400000Z") == "2014-01-01T00:41:55.400000"
    assert _time_text("2014-01-01 00:41:55.400000") == "2014-01-01T00:41:55.400000"
    assert _time_text(None) is None
    assert SOURCE_VALUES["ROMPLUS"] == "bulletin"


def test_expand_years_rejects_a_reversed_range():
    """A reversed range is an error. An empty year list would make convert_all convert every year."""
    from rose.convert import _expand_years

    assert _expand_years("2014,2018-2020") == [2014, 2018, 2019, 2020]
    with pytest.raises(ValueError, match="invalid year token"):
        _expand_years("2020-2018")


def _convert(counts, out_dir, catalog, physical, **kw):
    from rose import convert_year

    return convert_year(src_h5=str(counts), out_dir=str(out_dir), chunk_label="2099",
                        physical_h5=str(physical), catalog_csv=str(catalog), **kw)


@pytest.mark.parametrize("missing", ["src_h5", "stations_csv", "physical_h5"])
def test_convert_year_rejects_a_missing_input_path(synthetic_year, tmp_path, missing):
    """A path given but absent is an error, not a silent conversion without that input."""
    from rose import convert_year

    counts, physical, out_dir, catalog = synthetic_year
    paths = {"src_h5": str(counts), "physical_h5": str(physical), "stations_csv": None}
    paths[missing] = str(tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="not found"):
        convert_year(out_dir=str(out_dir), chunk_label="2099", catalog_csv=str(catalog), **paths)
    assert not out_dir.exists() or not any(out_dir.iterdir())


def test_convert_year_reads_flag_text_by_its_meaning(synthetic_year):
    counts, physical, out_dir, catalog = synthetic_year
    with h5py.File(counts, "r+") as h5:
        h5["2099_0000001/waveforms/RO.MLR..BH"].attrs["p_arrival_in_trace"] = "False"
        h5["2099_0000001/waveforms/RO.BZS..BH"].attrs["p_arrival_in_trace"] = np.bytes_(b"false")
        h5["2099_0000002/waveforms/RO.MLR..BH"].attrs["p_arrival_in_trace"] = "True"
    _convert(counts, out_dir, catalog, physical)
    flag = pd.read_csv(out_dir / "metadata2099.csv").set_index("trace_name_original")["trace_p_in_window"]
    assert not flag["2099_0000001_RO.MLR..BH"] and not flag["2099_0000001_RO.BZS..BH"]
    assert flag["2099_0000002_RO.MLR..BH"]


def test_convert_year_station_csv(synthetic_year, tmp_path):
    """Positions from the station CSV, elevation in m, an empty region written empty, and a
    station code listed twice refused."""
    counts, physical, out_dir, catalog = synthetic_year
    stations = tmp_path / "stations.csv"
    rows = [{"station": "MLR", "latitude": 45.49, "longitude": 25.95, "elevation": 1.36, "region": "Muntele Rosu"},
            {"station": "BZS", "latitude": 45.62, "longitude": 21.64, "elevation": 0.25, "region": None}]
    pd.DataFrame(rows).to_csv(stations, index=False)
    _convert(counts, out_dir, catalog, physical, stations_csv=str(stations))
    md = pd.read_csv(out_dir / "metadata2099.csv", keep_default_na=False).set_index("station_code")
    assert (md.loc["MLR", "station_elevation_m"] == 1360.0).all()
    assert (md.loc["MLR", "station_region"] == "Muntele Rosu").all()
    assert (md.loc["BZS", "station_region"] == "").all()

    pd.DataFrame(rows + [{**rows[0], "latitude": 45.0}]).to_csv(stations, index=False)
    with pytest.raises(ValueError, match="more than once"):
        _convert(counts, out_dir, catalog, physical, stations_csv=str(stations), overwrite=True)


@pytest.mark.parametrize("damage", ["missing E", "short N"])
def test_convert_year_refuses_incomplete_components(synthetic_year, damage):
    """A missing component or one of another length stops the run: no station is left out
    and no component is cut or padded."""
    counts, physical, out_dir, catalog = synthetic_year
    with h5py.File(counts, "r+") as h5:
        g = h5["2099_0000002/waveforms/RO.BZS..BH"]
        if damage == "missing E":
            del g["E"]
        else:
            del g["N"]
            g.create_dataset("N", data=np.ones(5000, dtype=np.float32))
    with pytest.raises(ValueError, match="RO.BZS..BH: component"):
        _convert(counts, out_dir, catalog, physical)
    assert not any(out_dir.iterdir())


def test_failed_overwrite_keeps_the_existing_chunk(synthetic_year, tmp_path):
    """Inputs are checked before anything is replaced, and the chunk is renamed into place
    only when complete, so a failed overwrite leaves the old chunk and no partial file."""
    counts, physical, out_dir, catalog = synthetic_year
    _convert(counts, out_dir, catalog, physical)
    before = {p.name: p.read_bytes() for p in out_dir.iterdir()}
    with pytest.raises(FileNotFoundError, match="Event catalog not found"):
        _convert(counts, out_dir, tmp_path / "absent.csv", physical, overwrite=True)
    with h5py.File(counts, "r+") as h5:
        del h5["2099_0000002/waveforms/RO.BZS..BH/Z"]
    with pytest.raises(ValueError, match="component Z is missing"):
        _convert(counts, out_dir, catalog, physical, overwrite=True)
    assert {p.name: p.read_bytes() for p in out_dir.iterdir()} == before


def test_convert_all_takes_the_years_as_an_array(tmp_path: Path):
    """``years`` is any iterable of years, a NumPy array too."""
    from rose import convert_all

    src = tmp_path / "src"
    src.mkdir()
    _write_native_counts_h5(src / "2099_TEST_counts.h5")
    catalog = tmp_path / "catalog.csv"
    _write_catalog_csv(catalog)
    n = convert_all(src_dir=str(src), out_dir=str(tmp_path / "out"), tag="TEST",
                    years=np.array([2098, 2099]), catalog_csv=str(catalog),
                    include_physical=False)
    assert n == 4


def test_convert_year_lists_its_chunk(synthetic_year):
    """convert_year adds its chunk to an existing chunks file, so SeisBench loads it."""
    counts, physical, out_dir, catalog = synthetic_year
    out_dir.mkdir()
    (out_dir / "chunks").write_text("2098\n")
    _convert(counts, out_dir, catalog, physical)
    assert (out_dir / "chunks").read_text().split() == ["2098", "2099"]
