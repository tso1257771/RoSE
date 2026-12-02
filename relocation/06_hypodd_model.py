"""The Koulakov model as a hypoDD model file (SIMULPS format, IMOD 9) for quakeconsensus.pipeline.hypodd.

The model is the same at every x and y: Vp and Vs of koulakov2010_table2.csv (16 nodes, 0-220 km), the model
of the travel-time tables. The depth nodes are the table depths, so the ray tracer's linear interpolation in
depth is that of 02_velocity.py. A node at -5 km (above the highest station) and one at 250 km take the
values of the first and last levels. x and y nodes: every 20 km over the box in hypoDD's frame and one plane
600 km from the origin on each side; the model does not change with x and y, so the spacing does not change
the velocities. The origin is the centre of the box.

The file is written by quakeconsensus.pipeline.hypodd.write_model, from nodes on a 0.5 degree grid over the
box with one value per depth. Check: Vp and Vs read back from the file every 1 km from -3 to 230 km against
the table interpolated linearly.

Writes work/hypodd/vel3d.mod and work/hypodd_model.json.
"""
import numpy as np
import pandas as pd
from quakeconsensus.pipeline import hypodd

import common as C

OUT = C.WORK / "hypodd"
ORIGIN = (round(sum(C.BOX["lat"]) / 2, 4), round(sum(C.BOX["lon"]) / 2, 4))
H_KM, OUTER_KM, Z_TOP, Z_BOTTOM = 20, 600, -5.0, 250.0


def read_model(path):
    """x, y, z nodes and Vp, Vp/Vs (nx, ny, nz) of a file written by hypodd.write_model."""
    lines = path.read_text().splitlines()
    nx, ny, nz = (int(v) for v in lines[0].split()[1:])
    x, y, z = (np.array(lines[i].split(), float) for i in (1, 2, 3))
    vals = np.array([float(t) for line in lines[6:6 + 2 * ny * nz] for t in line.split()])
    vp, ratio = (vals[k * nx * ny * nz:(k + 1) * nx * ny * nz].reshape(nz, ny, nx).transpose(2, 1, 0)
                 for k in (0, 1))
    return x, y, z, vp, ratio


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    k = C.read_koulakov()
    lon = np.arange(C.BOX["lon"][0] - 1, C.BOX["lon"][1] + 1.01, 0.5)
    lat = np.arange(C.BOX["lat"][0] - 1, C.BOX["lat"][1] + 1.01, 0.5)
    LON, LAT = np.meshgrid(lon, lat)
    nodes = {w: pd.concat([pd.DataFrame({"lon": LON.ravel(), "lat": LAT.ravel(), "dep": d, "v": v})
                           for d, v in zip(k["depth"], k[w])], ignore_index=True) for w in ("vp", "vs")}
    xs, ys, zs = hypodd.model_nodes(C.region(), ORIGIN, h=H_KM, outer_km=OUTER_KM,
                                    z_km=tuple(float(d) for d in k["depth"]), z_outer=(Z_TOP, Z_BOTTOM))
    path = OUT / "vel3d.mod"
    info = hypodd.write_model(path, nodes["vp"], nodes["vs"], ORIGIN, xs, ys, zs)

    x, y, z, vp, ratio = read_model(path)
    zt = np.arange(-3.0, 231.0)
    ref_vp = np.interp(np.maximum(zt, 0), k["depth"], k["vp"])
    ref_vs = np.interp(np.maximum(zt, 0), k["depth"], k["vs"])
    lateral = float(max(np.ptp(vp, axis=(0, 1)).max(), np.ptp(ratio, axis=(0, 1)).max()))
    C.write_json(C.WORK / "hypodd_model.json", {
        "model_sha256": C.sha256(C.KOULAKOV), "origin_lat_lon": ORIGIN, "h_km": H_KM, "outer_km": OUTER_KM,
        "shape": list(info["shape"]), "x_km": [float(x[0]), float(x[-1])], "y_km": [float(y[0]), float(y[-1])],
        "z_km": z.tolist(), "vp_range": info["vp"], "vpvs_range": info["vpvs"],
        "check_lateral_variation_max": lateral,
        "check_vp_max_abs_kms": float(np.abs(np.interp(zt, z, vp[0, 0]) - ref_vp).max()),
        "check_vs_max_abs_kms": float(np.abs(np.interp(zt, z, vp[0, 0] / ratio[0, 0]) - ref_vs).max()),
        "file_sha256": C.sha256(path)})
    print(C.read_json(C.WORK / "hypodd_model.json"))


if __name__ == "__main__":
    main()
