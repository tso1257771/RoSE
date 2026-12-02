"""Travel-time tables of the 203 sites on the velocity grid, with PyKonal (eik_pykonal.py).

The sites are placed where ADLoc places them (quakeconsensus adloc._sites), and the tables are written
under the name quakeconsensus ADLoc3D looks for in its cache folder, so ADLoc3D loads them instead of
building its own (first-order) tables. eik_pykonal.py runs in the Python named by ROSE_PYKONAL_PYTHON
(default: this Python) with 10 workers.

Writes ROSE_RELOCATION_TABLES (default work/tables): tt_<hash>.npy, its .json, sites_xyz.csv and
fingerprint.json (file name, shape, SHA-1 of a strided sample), which every later step checks.
"""
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import common as C

WORKERS = 10


def main():
    from quakeconsensus.pipeline.adloc import ADLoc3D, _sites

    reg = C.region()
    sites = pd.read_csv(C.WORK / "sites.csv")
    assert sites["station"].is_unique
    npz = C.WORK / "velocity.npz"
    C.TABLES.mkdir(parents=True, exist_ok=True)
    path = C.TABLES / ADLoc3D.table_name(sites, npz, reg)
    st = _sites(sites, reg.proj())
    assert st["station"].tolist() == sites["station"].tolist()
    st[["station", "x_km", "y_km", "z_km"]].to_csv(C.TABLES / "sites_xyz.csv", index=False)
    t0 = time.time()
    py = os.environ.get("ROSE_PYKONAL_PYTHON", sys.executable)
    subprocess.run([py, str(C.HERE / "eik_pykonal.py"), str(npz), str(C.TABLES / "sites_xyz.csv"), str(path),
                    "--workers", str(WORKERS)], check=True)
    x, y, z = C.grid_axes(reg)
    tt = np.load(path, mmap_mode="r")
    assert tt.shape == (2, len(sites), len(x), len(y), len(z))
    fp = {"file": path.name, "shape": list(tt.shape), "dtype": str(tt.dtype),
          "sha1_strided": C.table_fingerprint(tt), "velocity_sha256": C.sha256(npz),
          "build_s": round(time.time() - t0, 1)}
    C.write_json(C.TABLES / "fingerprint.json", fp)
    C.write_json(C.WORK / "tables.json", fp)
    print(fp)


if __name__ == "__main__":
    main()
