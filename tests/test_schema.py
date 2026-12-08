"""The release headers of rose.schema (data version 8), and the release itself when ROSE_V8_DIR is set."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from rose import schema

SEISBENCH_TYPED = {"trace_name", "trace_npts", "trace_sampling_rate_hz", "trace_p_arrival_sample",
                   "trace_s_arrival_sample", "trace_start_time", "source_origin_time", "source_magnitude",
                   "source_magnitude_type", "source_magnitude_author", "split", "trace_category"}


def test_headers_are_unique_and_complete():
    for cols in (schema.EVENT_COLUMNS, schema.PICK_COLUMNS, schema.EPOCH_COLUMNS, schema.FLAG_COLUMNS,
                 schema.METADATA_COLUMNS, schema.METADATA_COLUMNS + schema.NOISE_COLUMNS):
        assert len(cols) == len(set(cols))
    assert [len(c) for c in (schema.EVENT_COLUMNS, schema.PICK_COLUMNS, schema.EPOCH_COLUMNS, schema.FLAG_COLUMNS,
                             schema.METADATA_COLUMNS, schema.NOISE_COLUMNS)] == [41, 14, 19, 11, 68, 4]
    assert SEISBENCH_TYPED <= set(schema.METADATA_COLUMNS)


def test_renamed_and_dropped_names_are_gone():
    for old, new in schema.RENAMED_V8["Enhanced_ROMPLUS_catalog.csv"].items():
        assert old not in schema.EVENT_COLUMNS and new in schema.EVENT_COLUMNS
    for old, new in schema.RENAMED_V8["metadata"].items():
        assert old not in schema.METADATA_COLUMNS and new in schema.METADATA_COLUMNS
    for c in schema.DROPPED_V8["metadatanoise"]:
        assert c not in schema.METADATA_COLUMNS + schema.NOISE_COLUMNS
    # Values computed on data outside the release (build records only).
    assert set(schema.DROPPED_V8["Enhanced_ROMPLUS_picks.csv"]) == {"final_snr"}
    assert not {"final_snr", "selection_snr"} & set(schema.PICK_COLUMNS)
    assert not any(c.startswith("trace_screen_") for c in schema.METADATA_COLUMNS + schema.NOISE_COLUMNS)
    assert set(schema.BUILD_RECORD_COLUMNS["metadatanoise"]) <= set(schema.DROPPED_V8["metadatanoise"])
    # The SeisBench label search (trace_*_arrival_sample) finds only the two labels.
    found = [c for c in schema.METADATA_COLUMNS if re.fullmatch(r"trace_.*_arrival_sample", c)]
    assert found == ["trace_p_arrival_sample", "trace_s_arrival_sample"]


@pytest.mark.skipif(not os.environ.get("ROSE_V8_DIR"), reason="set ROSE_V8_DIR to a data version 8 folder")
def test_release_headers():
    root = Path(os.environ["ROSE_V8_DIR"])

    def header(p):
        return p.open().readline().rstrip("\n").split(",")

    assert header(root / "Enhanced_ROMPLUS_catalog.csv") == schema.EVENT_COLUMNS
    assert header(root / "Enhanced_ROMPLUS_picks.csv") == schema.PICK_COLUMNS
    assert header(root / "rose_channel_epochs.csv") == schema.EPOCH_COLUMNS
    assert header(root / "rose_trace_flags.csv") == schema.FLAG_COLUMNS
    metas = sorted((root / "rose").glob("metadata*.csv"))
    assert metas, f"no metadata*.csv under {root / 'rose'}"
    for p in metas:
        want = schema.METADATA_COLUMNS + (schema.NOISE_COLUMNS if "noise" in p.name else [])
        assert header(p) == want, p.name
