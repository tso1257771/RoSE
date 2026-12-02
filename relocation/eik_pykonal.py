"""Travel-time tables with PyKonal's PointSourceSolver, in the layout of ADLoc's tables.

03_tables.py runs it as a subprocess in the Python named by ROSE_PYKONAL_PYTHON (PyKonal 0.4.1 needs
NumPy 2, the ADLoc environment has NumPy 1).

PointSourceSolver (White et al., 2020) solves the eikonal equation by fast marching. Around the source it
first solves on a fine spherical grid (radial step h/8, 64 radial nodes, so out to 8 h), then carries those
times onto the Cartesian grid and marches on. This removes most of the error of a point source on a coarse
grid. The frame is flat (no Earth flattening), as in ADLoc.

Usage:
  eik_pykonal.py VELOCITY.npz SITES.csv OUT.npy [--workers N]
VELOCITY.npz  vp, vs (km/s, nx, ny, nz), grid0_km (x, y, z of the first node, km, z down), h (km)
SITES.csv     station, x_km, y_km, z_km (ADLoc frame, z down; quakeconsensus adloc._sites)
OUT.npy       float32 (2, n_sites, nx, ny, nz), phase 0 = P, 1 = S (ADLoc's table layout);
              written as OUT.partial.npy and renamed when complete. OUT.json gives the settings.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

_G = {}


def solve(v, grid0, h, src):
    """Times (s) on the grid from a point source at src = (x, y, z) km."""
    import pykonal

    s = pykonal.solver.PointSourceSolver(coord_sys="cartesian")
    s.velocity.min_coords = float(grid0[0]), float(grid0[1]), float(grid0[2])
    s.velocity.node_intervals = h, h, h
    s.velocity.npts = v.shape
    s.velocity.values = v
    s.src_loc = np.asarray(src, float)
    s.solve()
    return np.asarray(s.tt.values, dtype=np.float32)


def _init(npz, out):
    g = np.load(npz)
    _G["v"] = (np.ascontiguousarray(g["vp"], float), np.ascontiguousarray(g["vs"], float))
    _G["grid0"], _G["h"] = np.asarray(g["grid0_km"], float), float(g["h"])
    _G["tt"] = np.load(out, mmap_mode="r+")


def _job(args):
    p, i, src = args
    t0 = time.time()
    tt = solve(_G["v"][p], _G["grid0"], _G["h"], src)
    if not np.isfinite(tt).all():
        raise RuntimeError(f"non-finite times for phase {p} site {i}")
    _G["tt"][p, i] = tt
    _G["tt"].flush()
    return p, i, time.time() - t0


def build(npz, sites_csv, out, workers=8):
    import pykonal

    out = Path(out)
    g = np.load(npz)
    shape = g["vp"].shape
    assert g["vs"].shape == shape
    sites = pd.read_csv(sites_csv)
    tmp = out.with_suffix(".partial.npy")
    full = (2, len(sites), *shape)
    tt = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=full)
    del tt
    jobs = [(p, i, (r.x_km, r.y_km, r.z_km)) for p in (0, 1)
            for i, r in enumerate(sites.itertuples(index=False))]
    t0 = time.time()
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(str(npz), str(tmp))) as pool:
        for k, (p, i, dt) in enumerate(pool.imap_unordered(_job, jobs)):
            if k % 20 == 0 or k == len(jobs) - 1:
                print(f"{time.strftime('%F %T')} {k + 1}/{len(jobs)} phase {'PS'[p]} "
                      f"{sites['station'][i]} {dt:.1f} s", flush=True)
    os.replace(tmp, out)
    out.with_suffix(".json").write_text(json.dumps({
        "solver": "pykonal.solver.PointSourceSolver (cartesian), default near field "
                  "(drho = h/8, nrho 64, ntheta 33, nphi 64)",
        "pykonal": pykonal.__version__, "numpy": np.__version__, "stations": sites["station"].tolist(),
        "shape": list(full), "build_s": round(time.time() - t0, 1), "workers": workers}, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("velocity")
    ap.add_argument("sites")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    build(a.velocity, a.sites, a.out, a.workers)
