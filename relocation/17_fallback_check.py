"""Would the release be better without the fallback to the bulletin hypocentre? (optional; not part of the release)

Source codes of the release (as 16_geometry_check.py): 0 hypoDD result kept; 1 ADLoc start, not relocated by hypoDD;
2 bulletin, ADLoc did not locate the event; 3 bulletin, free ADLoc depth 10 km or more from raw_depth; 4 bulletin, free
ADLoc depth 1.1 km or shallower; 5 bulletin, crustal hypoDD result that fails the depth rule of 09_product.py.
"No fallback" gives codes 0 and 5 the hypoDD result and codes 1, 3 and 4 the free ADLoc solution with station terms
(adloc_catalog.csv). hypoDD never ran on codes 3 and 4 (their start was the bulletin), so a hypoDD location for them
would need a new hypoDD run. Code 2 has no alternative.

Absolute measures, as an earlier run of the same method (--earlier-run, not in this repository), which this run first
reproduces on its 15,774 hypoDD results: release picks at the sites of work/sites.csv whose station code is the STA of the stream, the
tables of step 3 read as ADLoc reads them, no station terms.
  mae        mean |TRes| at the hypocentre's own origin time
  mae_refit  mean |TRes - median TRes| (the origin time refit)
  sp_near    mean |observed - predicted S-P| at stations with a P and an S pick within 30 km of the no-fallback
             epicentre (the same stations for every hypocentre of an event)
  wadati     |Wadati origin time - origin time| (adloc3d romplus_check/wadati.csv; no velocity model)
Every measure except wadati is computed in our model, which our locations fit by construction: a measure that favours
the bulletin is strong evidence, one that favours our location weak evidence. mae favours our locations most and has
no vote.
External: ISC-EHB and ISC pP depths, ISC explosion types (adloc3d isc_check/matched.csv).
Structure: free ADLoc depth at its shallow bound (the shallowest depth in adloc_catalog.csv), inliers and gap of the
free ADLoc solution, nearest station with a P and an S pick against the depth of the alternative.
Relative geometry of code 5: the cross-correlation links of the GrowClust3D run starts-stream (step 16) whose pair
has a code 5 event, less each pair's median, scored at the release positions and at the no-fallback positions
(hypoDD did not use the lags).

Verdict rule, fixed before any result: per group and measure, the median paired difference (bulletin minus
alternative) with a 95 % bootstrap interval over events (2,000 resamples, seed 0): "alternative better" or "bulletin
better" when the interval excludes 0, "no clear difference" otherwise, "cannot be judged" under 20 events. Summary of a
group over mae_refit, sp_near and wadati: "bulletin better" with two or more "bulletin better" and no "alternative
better", "alternative better" the other way round, "mixed" otherwise.
Groups, fixed before any result: release code x region (as step 16: the Gorj box of paper/fig05_relocate.py, then the depth class) x
fixed bulletin depth; for codes 0 and 1 also the depth difference from the bulletin (under 2, 2-5, 5-10 km) and, in
the crustal regions, whether the nearest station with a P and an S pick lies within the depth of the alternative.

Usage: 17_fallback_check.py  (loads the tables: run as a unit)
Writes work/fallback_check/check.json, groups.csv and by_event.csv.gz.
"""
from __future__ import annotations

import argparse
import importlib
import json

import numpy as np
import pandas as pd

import common as C

G16 = importlib.import_module("16_geometry_check")
F = G16.F
OUT = C.WORK / "fallback_check"
LOCAL = G16.LOCAL
COLS = G16.COLS
NEAR_KM = 30.0
MEAS = ("mae", "mae_refit", "sp_near", "wadati")
VOTE = ("mae_refit", "sp_near", "wadati")
CRUSTAL_REGIONS = ("gorj", "other_crustal", "vrancea_crustal")
EARLIER_KEYS = {"hypoDD": "hypodd", "ADLoc": "adloc", "bulletin": "bulletin"}


def km(lat1, lon1, lat2, lon2):
    """Epicentral distance (km), flat earth."""
    return np.hypot((lat2 - lat1) * 111.19, (lon2 - lon1) * 111.19 * np.cos(np.radians(lat1)))


def measures(hyps, ref, wadati, times):
    """hyps: name -> frame (time, latitude, longitude, depth) by event id, NaN where the event has no such hypocentre;
    ref: the no-fallback epicentre (latitude, longitude). Returns the measures per event."""
    pk, _ = C.load_picks()                                    # drops picks whose code is not the STA of the stream
    sites = pd.read_csv(C.WORK / "sites.csv").astype({"station": str}).set_index("station")
    pk = pk[pk["station"].isin(sites.index) & pk["event_id"].isin(ref.index)].reset_index(drop=True)
    out = pd.DataFrame(index=ref.index)
    for h, L in hyps.items():
        e = L.reindex(pk["event_id"])
        ok = e["depth"].notna().to_numpy()
        tt = np.full(len(pk), np.nan)
        tt[ok] = times(e["latitude"].to_numpy()[ok], e["longitude"].to_numpy()[ok], e["depth"].to_numpy()[ok],
                       pk["station"].to_numpy()[ok], pk["phase"].to_numpy()[ok])
        r = pd.Series(pk["time"].to_numpy() - e["time"].to_numpy() - tt, index=pk["event_id"].to_numpy()).dropna()
        g = r.groupby(level=0)
        out[f"mae_{h}"] = r.abs().groupby(level=0).mean()
        out[f"mae_refit_{h}"] = (r - g.transform("median")).abs().groupby(level=0).mean()
    sp = pk.pivot_table(index=["event_id", "station"], columns="phase", values="time").dropna(subset=["P", "S"])
    sp = sp.reset_index()
    sp["obs"] = sp["S"] - sp["P"]
    sp["epi_km"] = km(ref["latitude"].reindex(sp["event_id"]).to_numpy(), ref["longitude"].reindex(sp["event_id"]).to_numpy(),
                      sites["latitude"].reindex(sp["station"]).to_numpy(), sites["longitude"].reindex(sp["station"]).to_numpy())
    for h, L in hyps.items():
        e = L.reindex(sp["event_id"])
        ok = e["depth"].notna().to_numpy()
        la, lo, de = (e[c].to_numpy()[ok] for c in ("latitude", "longitude", "depth"))
        sta = sp["station"].to_numpy()[ok]
        pred = np.full(len(sp), np.nan)
        pred[ok] = times(la, lo, de, sta, np.full(ok.sum(), "S")) - times(la, lo, de, sta, np.full(ok.sum(), "P"))
        sp[f"err_{h}"] = np.abs(sp["obs"].to_numpy() - pred)
    near = sp[sp["epi_km"] <= NEAR_KM]
    for h in hyps:
        out[f"sp_near_{h}"] = near.groupby("event_id")[f"err_{h}"].mean()
        out[f"wadati_{h}"] = (wadati.reindex(ref.index) - hyps[h]["time"].reindex(ref.index)).abs()
    out["n_sp_near"] = near.groupby("event_id").size().reindex(ref.index).fillna(0).astype(int)
    out["nearest_s_km"] = sp.groupby("event_id")["epi_km"].min()
    out["n_picks"] = pk.groupby("event_id").size().reindex(ref.index).fillna(0).astype(int)
    return out


def verdict(d, rng):
    v = G16.boot_verdict(d, rng)
    v["verdict"] = {"catalogue better": "alternative better"}.get(v["verdict"], v["verdict"])
    v["share_alternative_better"] = v.pop("share_catalogue_better", None)
    return v


def summary_vote(vs):
    b = sum(vs[m]["verdict"] == "bulletin better" for m in VOTE)
    a = sum(vs[m]["verdict"] == "alternative better" for m in VOTE)
    if all(vs[m]["verdict"] == "cannot be judged" for m in VOTE):
        return "cannot be judged"
    return "bulletin better" if b >= 2 and a == 0 else "alternative better" if a >= 2 and b == 0 else "mixed"


def group_row(name, g, rng):
    row = {"group": name, "events": int(len(g))}
    vs = {}
    for m in MEAS:
        a, b = g[f"{m}_alt"].to_numpy(float), g[f"{m}_bulletin"].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        vs[m] = verdict(b[ok] - a[ok], rng)
        row[f"{m}_n"] = vs[m]["n"]
        row[f"{m}_median_alt"] = round(float(np.median(a[ok])), 3) if ok.any() else None
        row[f"{m}_median_bulletin"] = round(float(np.median(b[ok])), 3) if ok.any() else None
        row[f"{m}_share_alt_better"] = vs[m].get("share_alternative_better")
        row[f"{m}_verdict"] = vs[m]["verdict"]
    row["summary"] = summary_vote(vs)
    row["median_depth_alt_km"] = round(float(g["depth_alt"].median()), 2)
    row["median_depth_bulletin_km"] = round(float(g["depth_bulletin"].median()), 2)
    return row


def depth_check(g, ref, rng):
    """ISC depth (ref column) minus each depth; verdict on |error| (bulletin minus alternative)."""
    g = g[g[ref].notna()]
    if not len(g):
        return {"events": 0}
    ea, eb = (g["depth_alt"] - g[ref]).abs(), (g["depth_bulletin"] - g[ref]).abs()
    v = verdict((eb - ea).to_numpy(), rng)
    return {"events": int(len(g)), "median_alt_minus_isc_km": round(float((g["depth_alt"] - g[ref]).median()), 2),
            "median_bulletin_minus_isc_km": round(float((g["depth_bulletin"] - g[ref]).median()), 2),
            "median_abs_error_alt_km": round(float(ea.median()), 2), "median_abs_error_bulletin_km": round(float(eb.median()), 2),
            "verdict": v["verdict"], "ci95_km": v.get("ci95")}


def relative_code5(ev, cats, nofb, rng):
    info, table = F.table_of(G16.RUN)
    o_in, _, _ = F.input_origins(info)
    lk = pd.read_csv(G16.RUN / "links.csv.gz", dtype={"event_a": str, "event_b": str})
    c5 = set(ev.index[ev["hdd_code"] == 5])
    lk = lk[lk["event_a"].isin(c5) | lk["event_b"].isin(c5)]
    rows = F.residuals(F.cc_rows(lk, o_in), {"release": cats["hypoDD catalogue"], "no fallback": nofb}, table)
    pv = G16.fit_pairs(rows, ["release", "no fallback"])
    first5 = np.where(pv["a"].isin(c5), pv["a"], pv["b"])
    pv["region"] = ev.loc[first5, "region"].to_numpy()
    out = {"code5_events": len(c5), "code5_events_with_links": int(len((set(pv["a"]) | set(pv["b"])) & c5)),
           "links": int(len(rows)), "pairs": int(len(pv)), "units": []}
    for name, m in [("all", np.ones(len(pv), bool))] + [(r, (pv["region"] == r).to_numpy()) for r in G16.REGIONS]:
        q = pv[m]
        v = verdict((q["release"] - q["no fallback"]).to_numpy(), rng)
        out["units"].append({"unit": name, "pairs": v["n"],
                             "events": int(len(set(q["a"]) | set(q["b"]))),
                             "median_abs_release_s": round(float(q["release"].median()), 3) if len(q) else None,
                             "median_abs_no_fallback_s": round(float(q["no fallback"].median()), 3) if len(q) else None,
                             "share_no_fallback_better": v.get("share_alternative_better"), "verdict": v["verdict"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isc", default=str(LOCAL / "adloc3d/outputs/isc_check/matched.csv"))
    ap.add_argument("--wadati", default=str(LOCAL / "adloc3d/outputs/romplus_check/wadati.csv"))
    ap.add_argument("--earlier-run", default=str(LOCAL / "adloc3d/outputs/run_final_uniform/outside_rule_by_event.csv"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)

    ev, locs, cats = G16.load()
    cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str}).set_index("event_index").reindex(ev.index)
    code = ev["hdd_code"]
    bull = locs["bulletin"]
    rel_mask = ev["hyp_rel"].to_numpy()
    hyp = locs["hypoDD"].astype(float).copy()
    hyp.loc[~rel_mask] = np.nan
    ad = pd.read_csv(C.OUT / "adloc_catalog.csv", dtype={"event_id": str}).set_index("event_id").reindex(ev.index)
    adl = ad[COLS].astype(float)
    nofb = bull.copy()
    has_ad = adl["depth"].notna().to_numpy()
    nofb.loc[has_ad] = adl.loc[has_ad, COLS].to_numpy()
    nofb.loc[rel_mask] = hyp.loc[rel_mask, COLS].to_numpy()
    # checks: the no-fallback positions equal the release where the release did not fall back
    rel = cats["hypoDD catalogue"]
    same = code.isin([0, 1]).to_numpy()
    dpos = np.abs(nofb.loc[same, ["latitude", "longitude"]].to_numpy() - rel.loc[same, ["latitude", "longitude"]].to_numpy()).max()
    dz = np.abs(nofb.loc[same, "depth"].to_numpy() - rel.loc[same, "depth"].to_numpy()).max()
    assert dpos < 2e-6 and dz < 2e-3, f"no-fallback positions differ from the release for codes 0 and 1: {dpos} deg, {dz} km"
    assert has_ad[code.isin([1, 3, 4]).to_numpy()].all() and not has_ad[(code == 2).to_numpy()].any()
    assert rel_mask[code.isin([0, 5]).to_numpy()].all() and not rel_mask[code.isin([1, 2, 3, 4]).to_numpy()].any()

    wad = pd.read_csv(a.wadati, dtype={"event_id": str}).set_index("event_id")["t0_wadati"]
    times = C.Times()
    hyps = {"hypoDD": hyp, "ADLoc": adl, "bulletin": bull}
    m = measures(hyps, nofb[["latitude", "longitude"]], wad, times)

    # reproduce the earlier run (--earlier-run) on its hypoDD results
    earlier = pd.read_csv(a.earlier_run, dtype={"event_index": str}).set_index("event_index")
    valid = {}
    for h, k in EARLIER_KEYS.items():
        for meas in MEAS:
            d = (m[f"{meas}_{h}"].reindex(earlier.index) - earlier[f"{meas}_{k}"]).abs().dropna()
            valid[f"{meas}_{h}"] = {"n": int(len(d)), "max_abs_diff_s": round(float(d.max()), 5),
                                    "p99_abs_diff_s": round(float(d.quantile(0.99)), 5)}
    worst = max(v["p99_abs_diff_s"] for v in valid.values())
    print("reproduction of the earlier run, p99 |difference| (s):", worst, json.dumps(valid))
    assert worst < 0.005, "the measures do not reproduce the earlier run"

    # one row per event: the alternative of its code against the bulletin
    alt = np.where(code.isin([0, 5]), "hypoDD", np.where(code.isin([1, 3, 4]), "ADLoc", ""))
    e = pd.DataFrame({"code": code, "region": ev["region"], "depth_class": ev["depth_class"], "fixed": ev["fixed"].astype(int),
                      "alternative": alt}, index=ev.index)
    for meas in MEAS:
        e[f"{meas}_alt"] = np.select([alt == "hypoDD", alt == "ADLoc"], [m[f"{meas}_hypoDD"], m[f"{meas}_ADLoc"]], np.nan)
        e[f"{meas}_bulletin"] = m[f"{meas}_bulletin"]
    e["depth_alt"] = np.select([alt == "hypoDD", alt == "ADLoc"], [hyp["depth"], adl["depth"]], np.nan)
    e["depth_bulletin"] = bull["depth"]
    e["dz_alt_bulletin_km"] = e["depth_alt"] - e["depth_bulletin"]
    for c in ("n_sp_near", "nearest_s_km", "n_picks"):
        e[c] = m[c]
    e["adloc_depth"] = adl["depth"]
    e["adloc_inliers"] = ad["n_inliers"]
    e["adloc_gap"] = ad["azimuthal_gap"]
    bound = float(adl["depth"].min())
    e["adloc_at_bound"] = adl["depth"] <= bound + 1e-3
    isc = pd.read_csv(a.isc, dtype={"event_id": str}).set_index("event_id").reindex(ev.index)
    e["ehb_depth"], e["isc_pp_depth"] = isc["ehb_depth"], isc["isc_pp_depth"]
    e["isc_explosion"] = isc["explosion_types"].notna()
    e["daytime"] = pd.to_datetime(cat["raw_time"], format="ISO8601").dt.hour.between(6, 15).to_numpy()
    e["s_station_within_depth"] = e["nearest_s_km"] <= e["depth_alt"]
    e["bulletin_better_sp_near_and_wadati"] = (e["sp_near_bulletin"] < e["sp_near_alt"]) & (e["wadati_bulletin"] < e["wadati_alt"])

    # groups
    rows = []
    for c in (0, 1, 3, 4, 5):
        for r in G16.REGIONS:
            for fx in (0, 1):
                g = e[(e["code"] == c) & (e["region"] == r) & (e["fixed"] == fx)]
                if len(g):
                    rows.append({"code": c, "split": "region x fixed", **group_row(f"code {c}, {r}, fixed {fx}", g, rng)})
    bins = pd.cut(e["dz_alt_bulletin_km"].abs(), [0, 2, 5, 10], right=False, labels=["<2", "2-5", "5-10"])
    for c in (0, 1):
        for r in G16.REGIONS:
            for b in ["<2", "2-5", "5-10"]:
                g = e[(e["code"] == c) & (e["region"] == r) & (bins == b)]
                if len(g):
                    rows.append({"code": c, "split": "depth difference", **group_row(f"code {c}, {r}, |dz| {b} km", g, rng)})
            if r in CRUSTAL_REGIONS:
                for w in (True, False):
                    g = e[(e["code"] == c) & (e["region"] == r) & (e["s_station_within_depth"] == w)]
                    if len(g):
                        rows.append({"code": c, "split": "S station within depth",
                                     **group_row(f"code {c}, {r}, S station within depth: {w}", g, rng)})
    groups = pd.DataFrame(rows)

    structure = {}
    for c in range(6):
        g = e[e["code"] == c]
        has_alt = g["depth_alt"].notna()
        structure[str(c)] = {
            "events": int(len(g)), "regions": {k: int(v) for k, v in g["region"].value_counts().items()},
            "fixed_bulletin_depth": int(g["fixed"].sum()),
            "adloc_located": int(g["adloc_depth"].notna().sum()), "adloc_at_bound": int(g["adloc_at_bound"].sum()),
            "median_adloc_inliers": float(g["adloc_inliers"].median()) if g["adloc_inliers"].notna().any() else None,
            "median_adloc_gap_deg": round(float(g["adloc_gap"].median()), 1) if g["adloc_gap"].notna().any() else None,
            "median_nearest_s_km": round(float(g["nearest_s_km"].median()), 1) if g["nearest_s_km"].notna().any() else None,
            "median_depth_alt_km": round(float(g["depth_alt"].median()), 2) if has_alt.any() else None,
            "median_depth_bulletin_km": round(float(g["depth_bulletin"].median()), 2),
            "share_s_station_within_depth_alt": round(float(g.loc[has_alt, "s_station_within_depth"].mean()), 3)
            if has_alt.any() else None,
            "isc_explosion": int(g["isc_explosion"].sum()), "daytime_share": round(float(g["daytime"].mean()), 3),
            "with_ehb": int(g["ehb_depth"].notna().sum()), "with_isc_pp": int(g["isc_pp_depth"].notna().sum())}
    external = {}
    for c in (0, 1, 3, 4, 5):
        g = e[e["code"] == c]
        x = g[g["isc_explosion"]]
        external[str(c)] = {"ehb": depth_check(g, "ehb_depth", rng), "isc_pp": depth_check(g, "isc_pp_depth", rng),
                            "explosions": {"events": int(len(x)),
                                           "median_depth_alt_km": round(float(x["depth_alt"].median()), 2) if len(x) else None,
                                           "median_depth_bulletin_km": round(float(x["depth_bulletin"].median()), 2) if len(x) else None,
                                           "share_alt_depth_le_2km": round(float((x["depth_alt"] <= 2).mean()), 3) if len(x) else None,
                                           "share_bulletin_depth_le_2km": round(float((x["depth_bulletin"] <= 2).mean()), 3) if len(x) else None}}
    relc5 = relative_code5(ev, cats, nofb, rng)

    report = {"settings": {"near_km": NEAR_KM, "min_events": G16.MIN_N, "nboot": G16.NBOOT, "vote": list(VOTE),
                           "adloc_shallow_bound_km": bound},
              "earlier_run_reproduction": valid, "structure": structure, "groups": rows, "external": external,
              "relative_code5": relc5,
              "flag_bulletin_better_sp_near_and_wadati": {str(c): int(e.loc[e["code"] == c, "bulletin_better_sp_near_and_wadati"].sum())
                                                         for c in (0, 1, 3, 4, 5)}}
    C.write_json(OUT / "check.json", report)
    groups.to_csv(OUT / "groups.csv", index=False)
    e.to_csv(OUT / "by_event.csv.gz", index_label="event_id", float_format="%.4f")
    show = ["group", "events", "sp_near_median_alt", "sp_near_median_bulletin", "sp_near_verdict", "wadati_verdict",
            "mae_refit_verdict", "summary"]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 60):
        print(groups[show].to_string(index=False))
    print(json.dumps({"structure": structure, "relative_code5": relc5}, indent=1, default=str))


if __name__ == "__main__":
    main()
