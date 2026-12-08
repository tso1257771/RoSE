"""Tests for helpers of the example scripts, loaded from examples/ by file path."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def ground_motion():
    spec = importlib.util.spec_from_file_location("example_03", EXAMPLES / "03_event_ground_motion.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_envelope_coda_end_follows_the_decay_after_the_peak(ground_motion):
    """A quiet stretch between the S pick and the main burst does not end the
    envelope coda window: it ends where the envelope has decayed after its peak."""
    sr = 100.0
    rng = np.random.default_rng(0)
    vel = 0.01 * rng.normal(size=6000)
    vel[2000:4000] += np.exp(-np.arange(2000) / (3.0 * sr)) * rng.normal(size=2000)
    end = ground_motion.envelope_coda_end(vel, sr, s_sample=1000)
    assert 2500 < end < 4000


def test_velocity_stream_skips_a_response_without_stages(ground_motion):
    """A channel whose station file gives a sensitivity but no response stages
    (as for some RO streams of the release) skips the station, it does not stop
    the example."""
    from obspy import Stream, Trace, UTCDateTime
    from obspy.core.inventory import Channel, Inventory, Network, Response, Station
    from obspy.core.inventory.response import InstrumentSensitivity

    t0 = UTCDateTime(2018, 10, 28)
    response = Response(instrument_sensitivity=InstrumentSensitivity(1e9, 1.0, "M/S", "COUNTS"))
    channels = [Channel(f"HH{c}", "", 45.0, 26.0, 0.0, 0.0, sample_rate=100.0,
                        start_date=t0 - 86400, response=response) for c in "ZNE"]
    inventory = Inventory([Network("RO", stations=[Station("AAA", 45.0, 26.0, 0.0, channels=channels)])])
    stream = Stream([Trace(np.random.default_rng(0).normal(size=3000),
                           header={"network": "RO", "station": "AAA", "channel": f"HH{c}",
                                   "starttime": t0, "sampling_rate": 100.0}) for c in "ZNE"])

    class _Cache:
        def get(self, net, sta):
            return inventory

    info = {"trace_status_physical": "ok", "idx": 0}
    assert ground_motion.get_velocity_stream(stream, "AAA", _Cache(), None, info) is None


def test_pgd_is_integrated_from_the_record_start(ground_motion):
    """PGD is the largest displacement inside the window, with displacement integrated
    from the start of the record, not reset to zero at the window start."""
    from obspy import Stream, Trace

    sr = 100.0
    vel = np.zeros(3000)
    vel[:1000] = 1.0                       # 1 m/s for the first 10 s, then at rest
    st = Stream([Trace(vel.copy(), header={"sampling_rate": sr, "channel": f"HH{c}"}) for c in "EN"])
    gm = ground_motion.measure_ground_motion(st, 10.0, 20.0)
    assert gm["pgd"] == pytest.approx(10.0, rel=1e-3)
    assert gm["pgv"] == 0.0
