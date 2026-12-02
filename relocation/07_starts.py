"""Starts of the final hypoDD run: one rule for every event.

An event starts from its ADLoc location with station terms (adloc_catalog.csv) when ADLoc located it, its
depth lies within 10 km of the bulletin depth (|depth - raw_depth| < 10 km), and it is deeper than 1.1 km.
Otherwise it starts from its bulletin origin (raw_*), labelled ROMPLUS as in the release catalogue.
Column reason: relocated, not_located, fallback_dz_ge_10km, fallback_depth_le_1p1km (an event failing both
depth parts counts as fallback_dz_ge_10km).

Writes work/starts.csv (one row per event, sorted by event_id: the rule columns and the start time,
latitude, longitude, depth, with ADLoc's rms and n_inliers for ADLoc starts) and work/starts.json.
"""
import numpy as np
import pandas as pd

import common as C


def main():
    seeds = pd.read_csv(C.WORK / "seeds.csv", dtype={"event_id": str}).set_index("event_id").sort_index()
    adloc = pd.read_csv(C.OUT / "adloc_catalog.csv", dtype={"event_id": str}).set_index("event_id")

    s = seeds[["depth_class"]].copy()
    s["raw_depth"] = seeds.depth
    s["adloc_located"] = s.index.isin(adloc.index)
    z = adloc.depth.reindex(s.index)
    s["dz_adloc_raw"] = z - s.raw_depth
    s["rule_dz"] = s.dz_adloc_raw.abs() < 10
    s["rule_depth"] = z > 1.1
    s["reason"] = np.select([~s.adloc_located, ~s.rule_dz, ~s.rule_depth],
                            ["not_located", "fallback_dz_ge_10km", "fallback_depth_le_1p1km"], "relocated")
    s["start"] = np.where(s.reason == "relocated", "ADLoc", "ROMPLUS")

    cols = ["time", "latitude", "longitude", "depth", "rms", "n_inliers"]
    out = pd.DataFrame(index=s.index, columns=cols, dtype=float)
    ids = s.index[s.start == "ADLoc"]
    out.loc[ids, cols] = adloc.loc[ids, cols].to_numpy(float)
    raw = s.index[s.start == "ROMPLUS"]
    out.loc[raw, cols[:4]] = seeds.loc[raw, cols[:4]].to_numpy(float)
    s = s.join(out)
    s.insert(0, "time_iso", C.iso(s["time"]))
    s.reset_index().to_csv(C.WORK / "starts.csv", index=False, float_format="%.6f")

    C.write_json(C.WORK / "starts.json", {
        "rule": "ADLoc start when located, |depth - raw_depth| < 10 km and depth > 1.1 km; else the bulletin origin",
        "events": len(s), "adloc_located": int(s.adloc_located.sum()),
        "start": s.start.value_counts().to_dict(), "reason": s.reason.value_counts().to_dict(),
        "reason_by_class": {f"{c}/{r}": int(n) for (c, r), n in s.groupby(["depth_class", "reason"]).size().items()}})
    print(C.read_json(C.WORK / "starts.json"))


if __name__ == "__main__":
    main()
