"""Velocity grid of the relocation: Table 2 of Koulakov et al. (2010) (koulakov2010_table2.csv).

Vp and Vs at every node are the table interpolated linearly in depth (depths above 0 km take the 0 km
values); the model does not change with x and y. Grid: the box of common.BOX at 3 km, x and y with two
cells beyond the box, z from -3 to 198 km.

Writes work/velocity.npz (vp, vs in km/s with shape nx, ny, nz; grid0_km; h: the layout of
quakeconsensus.pipeline.adloc.load_grid) and work/velocity.json.
"""
import numpy as np

import common as C


def main():
    C.WORK.mkdir(parents=True, exist_ok=True)
    k = C.read_koulakov()
    reg = C.region()
    xg, yg, zg = C.grid_axes(reg)
    vp = np.empty((len(xg), len(yg), len(zg)))
    vs = np.empty_like(vp)
    for i, z in enumerate(zg):
        zc = max(z, 0.0)
        vp[:, :, i] = np.interp(zc, k["depth"], k["vp"])
        vs[:, :, i] = np.interp(zc, k["depth"], k["vs"])
    out = {"vp": vp, "vs": vs, "grid0_km": np.array([xg[0], yg[0], zg[0]]), "h": float(C.H_KM)}
    np.savez(C.WORK / "velocity.npz", **out)
    C.write_json(C.WORK / "velocity.json", {
        "model": "Koulakov et al. (2010) Table 2", "file_sha256": C.sha256(C.KOULAKOV),
        "box": C.BOX, "h_km": C.H_KM, "shape": list(vp.shape), "grid0_km": out["grid0_km"].tolist(),
        "vp_range": [float(vp.min()), float(vp.max())], "vs_range": [float(vs.min()), float(vs.max())]})
    print(C.read_json(C.WORK / "velocity.json"))


if __name__ == "__main__":
    main()
