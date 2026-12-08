"""Column order of the released tables from data version 8.

One list per file, in file order. relocation/25_release_tables.py writes the files with these headers and the
tests check them. Earlier data versions have other headers (docs/SEISBENCH_FORMAT.md, section "Changes between versions").
"""

from __future__ import annotations

# Enhanced_ROMPLUS_catalog.csv: identity, adopted hypocentre, magnitudes, pick statistics of the adopted
# hypocentre, bulletin origin and its errors, ADLoc solution and its errors, hypoDD solution and its errors.
EVENT_COLUMNS = [
    "event_index", "time", "latitude", "longitude", "depth", "source",
    "ML_ROMPLUS", "Mw_ROMPLUS", "ML_NIEP", "Mw_NIEP",
    "Nsta", "Npha", "gap", "TRes_MAE", "TRes_MedAE",
    "raw_time", "raw_lat", "raw_lon", "raw_depth", "raw_depth_fixed",
    "raw_time_err", "raw_smaj", "raw_smin", "raw_smaj_az", "raw_depth_err", "raw_rms",
    "time_ADLoc", "latitude_ADLoc", "longitude_ADLoc", "depth_ADLoc", "depth_at_limit_ADLoc",
    "ERH_ADLoc", "ERZ_ADLoc", "ERT_ADLoc",
    "time_hypoDD", "latitude_hypoDD", "longitude_hypoDD", "depth_hypoDD",
    "ERH_hypoDD", "ERZ_hypoDD", "ERT_hypoDD",
]

# Enhanced_ROMPLUS_picks.csv
PICK_COLUMNS = [
    "event_index", "station_id", "station", "phase_hint", "final_arrival", "pick_source", "repick_method",
    "manual_arrival", "theo_arrival", "TRes", "station_term", "back_azimuth", "epi_dist", "hyp_dist",
]

# rose_channel_epochs.csv
EPOCH_COLUMNS = [
    "network", "station", "location", "channel", "start_time", "end_time", "sample_rate_hz", "sensor",
    "input_unit", "sensitivity", "sensitivity_frequency_hz", "response", "stages_from",
    "stages_over_sensitivity", "earthquake_components", "earthquake_components_without_sensitivity",
    "noise_components", "noise_components_without_sensitivity", "flag",
]

# rose_trace_flags.csv
FLAG_COLUMNS = [
    "trace_name_original", "trace_chunk", "trace_category", "split", "station_network_code", "station_code",
    "station_location_code", "station_channel", "flag", "components", "note",
]

# rose/metadata{chunk}.csv (earthquake traces); the noise files start with the same columns.
METADATA_COLUMNS = [
    "trace_name", "trace_chunk", "trace_name_original", "split", "trace_category", "trace_start_time",
    "trace_sampling_rate_hz", "trace_dt_s", "trace_npts", "trace_component_order",
    "trace_native_sampling_rate_hz", "trace_units", "trace_unit_physical", "trace_status_physical",
    "trace_missing_response_components", "trace_sensitivity_z", "trace_sensitivity_n", "trace_sensitivity_e",
    "station_network_code", "station_code", "station_location_code", "station_channel", "station_latitude_deg",
    "station_longitude_deg", "station_elevation_m", "station_region",
    "trace_p_arrival_sample", "trace_p_arrival_time", "trace_p_status", "trace_p_repick_method",
    "trace_p_in_window", "trace_p_snr_db", "trace_p_manual_time", "trace_p_theoretical_time", "trace_p_residual_s",
    "trace_s_arrival_sample", "trace_s_arrival_time", "trace_s_status", "trace_s_in_window", "trace_s_snr_db",
    "trace_s_manual_time", "trace_s_theoretical_time", "trace_s_residual_s",
    "path_ep_distance_km", "path_hyp_distance_km", "path_back_azimuth_deg",
    "source_id", "source_origin_time", "source_latitude_deg", "source_longitude_deg", "source_depth_km",
    "source_catalog", "source_magnitude", "source_magnitude_type", "source_magnitude_author",
    "source_ml_romplus", "source_mw_romplus", "source_ml_niep", "source_mw_niep",
    "source_nsta", "source_npha", "source_gap_deg", "source_tres_mae_s", "source_tres_medae_s",
    "source_origin_time_raw", "source_latitude_raw_deg", "source_longitude_raw_deg", "source_depth_raw_km",
]

# rose/metadatanoise{year}.csv: METADATA_COLUMNS, then these.
NOISE_COLUMNS = [
    "trace_window_position", "trace_reference_event_id", "trace_reference_p_time", "trace_end_to_reference_p_s",
]

# Columns of versions 1 to 7 that version 8 leaves out because they were computed on data that the release does not
# contain, so that no user can recompute them from the released files: the SNR that the build compared when it chose
# a pick time (on the RED-PAN input slice of the stream) and the picker maxima of the noise screening (on the 200 s
# record before the reference P, of which a noise window is 100 s). Versions 1 to 7 hold them; docs/SEISBENCH_FORMAT.md,
# "Pick table" and "Noise chunks", gives the rules they describe.
BUILD_RECORD_COLUMNS = {
    "Enhanced_ROMPLUS_picks.csv": ["final_snr"],
    "metadatanoise": [
        "trace_screen_record_max_score", "trace_screen_max_p_redpan_60s", "trace_screen_max_s_redpan_60s",
        "trace_screen_max_p_phasenetplus", "trace_screen_max_s_phasenetplus", "trace_screen_max_p_eqtransformer",
        "trace_screen_max_s_eqtransformer", "trace_screen_max_p_phasenet", "trace_screen_max_s_phasenet",
    ],
}

# Text format of every time cell from data version 8 (UTC, no zone letter).
TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"
TIME_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}$"

# Old name -> new name, data version 7 -> 8 (values: docs/SEISBENCH_FORMAT.md, "Changes between versions").
RENAMED_V8 = {
    "Enhanced_ROMPLUS_catalog.csv": {"TRes_MAD": "TRes_MedAE"},
    "rose_channel_epochs.csv": {"sample_rate": "sample_rate_hz"},
    "metadata": {"source_tres_mad_s": "source_tres_medae_s"},
}
DROPPED_V8 = {
    "Enhanced_ROMPLUS_picks.csv": BUILD_RECORD_COLUMNS["Enhanced_ROMPLUS_picks.csv"],
    "metadata": ["trace_completeness"],
    "metadatanoise": ["trace_completeness", "trace_screen_rule", "trace_screen_pick_threshold"]
    + BUILD_RECORD_COLUMNS["metadatanoise"],
}
