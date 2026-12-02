"""Where do the relocated catalogues give a better geometry than the ROMPLUS bulletin? (optional step after 15)

Units fixed before any result: four regions (gorj: the Gorj box of Fig. 5; vrancea_intermediate; vrancea_crustal;
other_crustal, without Gorj) and 0.5 degree cells of the bulletin epicentre. Relative and absolute geometry are
judged apart. Only events a program relocated and kept count (source code 0: the program's result, kept by the rule
of 09_product.py). Elsewhere a catalogue holds the ADLoc start (code 1) or the bulletin origin itself (codes 2 to 5).
The link pairs exist only among the 16,544 events whose start is ADLoc; the bulletin starts cannot be judged here.

Relative geometry: the cross-correlation differential times (links) of the GrowClust3D run starts-stream, each
pair's median residual removed, so that origin times and the part of the model common to a pair cancel. A pair's
value is the median absolute residual over its links, at each location set: bulletin (raw_time, raw_lat, raw_lon,
raw_depth), start (work/starts.csv), hypoDD (hypodd_events.csv), GrowClust3D (the run). Residuals as in
15_growclust_fit.py (its functions), with the travel times of step 3 at each location set.
  fit       every link. GrowClust3D fitted these times; hypoDD fitted the pick differential times the links
            refine. A description, not a test.
  held out  the sites with links, sorted by their number of links and dealt in turn into four folds (folds.json).
            GrowClust3D is run again without each fold (13_growclust.py --drop-sites, --tag fold<k>). The links of
            the full run at the fold's sites, less the pair's median over its links at the other sites, are scored.
            GrowClust3D without the fold has not seen them. hypoDD, the start and the bulletin used picks at these
            sites (RoSE's picks, or NIEP's), but none used the lags, so bulletin against hypoDD or start is on equal
            terms; none of the three is held out.
  pairs     a comparison takes the pairs whose two events have code 0 in that catalogue (for the fold runs: relocated
            and kept by the same rule). Each site lies in one fold, so each link is held out once; a pair's held-out
            value pools its links over the folds (for GrowClust3D without the sites: the links of the folds whose run
            relocated and kept both events). The unit of every count, bootstrap and threshold is the distinct pair.
  control   the links were made for the 20 nearest events within 10 km of each start, which favours the start's
            family; every comparison is repeated on the pairs whose two events are also within 10 km in the bulletin.
Absolute geometry:
  ISC       Vrancea intermediate-depth events with an EHB depth, or an ISC pP depth (adloc3d isc_check/matched.csv).
  explosions events the ISC Bulletin marks as explosions, located by KRSZO or BEO (isc_origins_parsed.csv; KRSZO
            first): every such event (427 of the 517 are KRSZO 'sx', suspected), and the known ones alone ('k' types). Grouped by those agencies' epicentres (single linkage within 5 km, 5 or more events), which none
            of the three catalogues made. Per group and catalogue, on the same events: distance of each epicentre
            from the events' median epicentre, and the depth (a quarry blast is at about 0 km).
Verdict of a comparison in a unit: d = (bulletin value) - (catalogue value) per pair (or event); the median of d
with a 95 % bootstrap interval (2,000 resamples, seed 0): "catalogue better" when the interval lies above 0,
"bulletin better" below 0, "no clear difference" otherwise, "cannot be judged" with fewer than 20 distinct pairs (or events) or fewer than
10 distinct events in the pairs (this second rule was added after the first run, which counted pair-fold rows).
Description only, no verdict: for GrowClust3D clusters of 20 or more events with code 0 in both catalogues, the
thickness (rms distance along the smallest principal axis) and the median 3-D distance to the nearest event, in each
location set. Focal mechanisms: the number of such clusters (30 or more events) with an EDRP90 mechanism of
uncertainty under 25 degrees, which decides whether a plane test has any power.

Usage: 16_geometry_check.py folds      writes work/geometry_check/folds.json and prints the four runs of step 13
       16_geometry_check.py score      after those runs: check.json, units.csv, shapes.csv, pairs.csv.gz,
                                       geometry_check.png
Options --isc DIR (matched.csv, isc_origins_parsed.csv) and --fm CSV (EDRP90 mechanisms) default to folders
beside this checkout (adloc3d, rose_first_motion). These tables are not in this repository.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

F = importlib.import_module("15_growclust_fit")
CM = importlib.import_module("14_growclust_compare")

G = C.WORK / "growclust"
RUN = G / "starts-stream"
OUT = C.WORK / "geometry_check"
K = 4
MIN_N = 20
MIN_EVENTS = 10
NEIGHBOUR_KM = 10.0
NBOOT = 2000
CELL_DEG = 0.5
CRUSTAL = ("other_crustal", "vrancea_crustal")
REGIONS = ("gorj", "vrancea_intermediate", "vrancea_crustal", "other_crustal")
REASON = {"not_located": 2, "fallback_dz_ge_10km": 3, "fallback_depth_le_1p1km": 4}
COLS = ["time", "latitude", "longitude", "depth"]
LOCAL = C.REPO.parent      # the tables of --isc and --fm are not in this repository
VERDICT_COLOR = {"catalogue better": "#0072B2", "no clear difference": "#BBBBBB", "bulletin better": "#D55E00",
                 "cannot be judged": "#FFFFFF"}


def fold_dir(k):
    return G / f"starts-stream-fold{k}"


def folds():
    n = pd.read_csv(RUN / "links.csv.gz", usecols=["station"])["station"].value_counts()
    order = sorted(n.index, key=lambda s: (-n[s], s))
    out = {f"fold{k}": {"sites": sorted(order[k::K]), "links": int(n[order[k::K]].sum())} for k in range(K)}
    OUT.mkdir(parents=True, exist_ok=True)
    C.write_json(OUT / "folds.json", out)
    for k, v in out.items():
        print(f"{k}: {len(v['sites'])} sites, {v['links']} links")
        print(f"  13_growclust.py --start starts --instrument stream --drop-sites {','.join(v['sites'])} --tag {k} --install $GC3D")


def kept(relocated, depth, raw_depth, depth_class):
    """The rule of 09_product.py: a crustal result whose depth (rounded to 1 m) is 10 km or more from raw_depth, or
    1.1 km or shallower, goes back to the bulletin origin."""
    zr = np.round(np.asarray(depth, float), 3)
    rd = np.asarray(raw_depth, float)
    bad = np.isin(np.asarray(depth_class), CRUSTAL) & ((np.abs(zr - rd) >= 10) | (zr <= 1.1))
    return np.asarray(relocated, bool) & ~bad


def codes(rel, keep, ev):
    c = np.where(ev["start"] == "ADLoc", 1, ev["reason"].map(REASON).fillna(-1)).astype(int)
    c = np.where(rel, 0, c)
    return np.where(rel & ~keep, 5, c)


def load():
    cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str})
    gorj = CM.gorj_box(cat)
    cat = cat.set_index("event_index")
    st = pd.read_csv(C.WORK / "starts.csv", dtype={"event_id": str}).set_index("event_id").reindex(cat.index)
    hyp = F.read_events(C.OUT / "hypodd_events.csv").reindex(cat.index)
    gc = F.read_events(RUN / "events.csv").reindex(cat.index)
    raw_depth = pd.to_numeric(cat["raw_depth"]).to_numpy(float)
    cls = st["depth_class"].to_numpy()
    bull = pd.DataFrame({"time": C.epoch(cat["raw_time"]), "latitude": pd.to_numeric(cat["raw_lat"]),
                         "longitude": pd.to_numeric(cat["raw_lon"]), "depth": raw_depth}, index=cat.index)
    hyp_rel = hyp["relocated"].fillna(False).astype(bool).to_numpy()
    gc_rel = gc["relocated"].fillna(False).astype(bool).to_numpy()
    hdd0 = kept(hyp_rel, hyp["depth"], raw_depth, cls)
    assert (hdd0 == (cat["source"] == "hypoDD").to_numpy()).all(), "the rule of 09_product.py does not give the release sources"
    gc0 = kept(gc_rel, gc["depth"], raw_depth, cls)
    lon0 = np.floor(bull["longitude"].to_numpy() / CELL_DEG) * CELL_DEG
    lat0 = np.floor(bull["latitude"].to_numpy() / CELL_DEG) * CELL_DEG
    ev = pd.DataFrame({"region": np.where(gorj, "gorj", cls), "depth_class": cls,
                       "fixed": (cat["raw_depth_fixed"] == 1).to_numpy(), "start": st["start"].to_numpy(),
                       "reason": st["reason"].to_numpy(), "hyp_rel": hyp_rel, "gc_rel": gc_rel, "hdd0": hdd0, "gc0": gc0,
                       "lon0": lon0, "lat0": lat0, "cluster": gc["cluster"].to_numpy()}, index=cat.index)
    ev["cell"] = [f"{a:.1f},{b:.1f}" for a, b in zip(lon0, lat0)]
    ev["hdd_code"] = codes(hyp_rel, hdd0, ev)
    ev["gc_code"] = codes(gc_rel, gc0, ev)
    # the GrowClust3D catalogue with the fallback of the release (as the glider page builds it)
    gcat = st[COLS].astype(float).copy()
    gcat.loc[gc_rel] = gc.loc[gc_rel, COLS].to_numpy()
    back = gc_rel & ~gc0
    gcat.loc[back] = bull.loc[back, COLS].to_numpy()
    hcat = pd.DataFrame({"time": C.epoch(cat["time"]), "latitude": cat["latitude"], "longitude": cat["longitude"],
                         "depth": cat["depth"]}, index=cat.index)
    locs = {"bulletin": bull, "start": st[COLS].astype(float), "hypoDD": hyp[COLS], "GrowClust3D": gc[COLS]}
    return ev, locs, {"bulletin": bull, "hypoDD catalogue": hcat, "GrowClust3D catalogue": gcat}


def boot_verdict(d, rng):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    out = {"n": int(n)}
    if n == 0:
        return {**out, "verdict": "cannot be judged"}
    out.update(median=round(float(np.median(d)), 4), share_catalogue_better=round(float(np.mean(d > 0)), 3))
    if n < MIN_N:
        return {**out, "verdict": "cannot be judged"}
    b = np.array([np.median(d[rng.integers(0, n, n)]) for _ in range(NBOOT)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    v = "catalogue better" if lo > 0 else "bulletin better" if hi < 0 else "no clear difference"
    return {**out, "ci95": [round(float(lo), 4), round(float(hi), 4)], "verdict": v}


def pair_frame(pv, ev, bull):
    a, b = ev.loc[pv["a"]], ev.loc[pv["b"]]
    proj = C.region().proj()
    A, B = bull.loc[pv["a"]], bull.loc[pv["b"]]
    xa, ya = proj(A["longitude"].to_numpy(), A["latitude"].to_numpy())
    xb, yb = proj(B["longitude"].to_numpy(), B["latitude"].to_numpy())
    sep = np.sqrt((xa - xb) ** 2 + (ya - yb) ** 2 + (A["depth"].to_numpy() - B["depth"].to_numpy()) ** 2)
    return pv.assign(bull_sep_km=sep, region=a["region"].to_numpy(), cell=a["cell"].to_numpy(), lon0=a["lon0"].to_numpy(),
                     lat0=a["lat0"].to_numpy(), fixed_any=a["fixed"].to_numpy() | b["fixed"].to_numpy(),
                     hdd0=a["hdd0"].to_numpy() & b["hdd0"].to_numpy(), gc0=a["gc0"].to_numpy() & b["gc0"].to_numpy())


def fit_pairs(rows, names):
    """Each pair's median absolute residual less the pair's median, over all its links (pairs with 2 or more)."""
    res = [f"res_{k}" for k in names]
    g = rows.groupby(["a", "b"])[res]
    centred = (rows[res] - g.transform("median")).abs()
    centred = centred[(rows.groupby(["a", "b"])["a"].transform("size") >= 2).to_numpy()]
    centred[["a", "b"]] = rows.loc[centred.index, ["a", "b"]]
    pv = centred.groupby(["a", "b"])[res].median().reset_index()
    return pv.rename(columns={f"res_{k}": k for k in names})


def holdout_pairs(lk, o_in, locs, table, ev, raw_depth):
    out, info = [], []
    fl = json.loads((OUT / "folds.json").read_text())
    for k, v in fl.items():
        run = fold_dir(k[-1])
        s = json.loads((run / "summary.json").read_text())
        assert sorted(s["dropped_sites"]) == v["sites"], f"{run.name} dropped other sites than {k}"
        gf = F.read_events(run / "events.csv").reindex(ev.index)
        rel = gf["relocated"].fillna(False).astype(bool).to_numpy()
        keep_f = pd.Series(kept(rel, gf["depth"], raw_depth, ev["depth_class"]), index=ev.index)
        held = lk[lk["station"].isin(v["sites"])][["event_a", "event_b"]].drop_duplicates()
        lkp = lk.merge(held, on=["event_a", "event_b"])
        names = [*locs, "GrowClust3D, held out"]
        rows = F.residuals(F.cc_rows(lkp, o_in), {**locs, "GrowClust3D, held out": gf[COLS]}, table)
        res = [f"res_{n}" for n in names]
        at = rows["station"].isin(v["sites"]).to_numpy()
        other = rows[~at].groupby(["a", "b"])[res].median()
        h = rows[at].join(other, on=["a", "b"], rsuffix="_other")
        has = h[f"{res[0]}_other"].notna().to_numpy()
        c = pd.DataFrame({n: (h[f"res_{n}"] - h[f"res_{n}_other"]).abs() for n in names})[has]
        c[["a", "b"]] = h.loc[has, ["a", "b"]].to_numpy()
        c["gcf0"] = keep_f.loc[c["a"]].to_numpy() & keep_f.loc[c["b"]].to_numpy()
        c["fold"] = k
        out.append(c)
        info.append({"fold": k, "sites": len(v["sites"]), "relocated_without_fold": int(rel.sum()),
                     "kept_without_fold": int(keep_f.sum()), "held_out_links": int(at.sum()),
                     "held_out_links_of_pairs_without_links_at_other_sites": int((~has).sum()),
                     "pairs": int(c[["a", "b"]].drop_duplicates().shape[0])})
    links = pd.concat(out, ignore_index=True)
    names = [*locs, "GrowClust3D, held out"]
    every = links.groupby(["a", "b"])[list(locs)].median().reset_index()
    gcl = links[links["gcf0"]].groupby(["a", "b"])[names].median().reset_index()
    return every, gcl, info, int(len(links))


def judge(p, comparisons, rng, by_cell=False):
    rows = []
    units = [("all", np.ones(len(p), bool))] + [(r, (p["region"] == r).to_numpy()) for r in REGIONS]
    units += [(f"{r}, a fixed bulletin depth", ((p["region"] == r) & p["fixed_any"]).to_numpy()) for r in REGIONS]
    units += [(f"{r}, free bulletin depths", ((p["region"] == r) & ~p["fixed_any"]).to_numpy()) for r in REGIONS]
    near = (p["bull_sep_km"] <= NEIGHBOUR_KM).to_numpy()
    units += [(f"{u}, within {NEIGHBOUR_KM:.0f} km in the bulletin", m & near) for u, m in units[:1 + len(REGIONS)]]
    if by_cell:
        units += [(f"cell {c}", (p["cell"] == c).to_numpy()) for c in sorted(p["cell"].unique())]
    for name, (cat, mask) in comparisons.items():
        m0 = p[mask].to_numpy() if isinstance(mask, str) else mask
        for u, m in units:
            q = p[m0 & m]
            q = q[np.isfinite(q["bulletin"] - q[cat])]
            n_ev = len(set(q["a"]) | set(q["b"]))
            v = boot_verdict(q["bulletin"] - q[cat], rng)
            if n_ev < MIN_EVENTS:
                v["verdict"] = "cannot be judged"
            rows.append({"comparison": name, "unit": u, "pairs": v["n"], "events": n_ev, "verdict": v["verdict"],
                         "median_d_s": v.get("median"), "ci95_s": v.get("ci95"),
                         "share_catalogue_better": v.get("share_catalogue_better"),
                         "median_abs_bulletin_s": round(float(q["bulletin"].median()), 4) if len(q) else None,
                         "median_abs_catalogue_s": round(float(q[cat].median()), 4) if len(q) else None})
    return rows


def isc_check(ev, cats, isc, rng):
    m = pd.read_csv(isc / "matched.csv", dtype={"event_id": str}).set_index("event_id").reindex(ev.index)
    out = {}
    for ref in ("ehb_depth", "isc_pp_depth"):
        sel = (m[ref].notna() & (ev["depth_class"] == "vrancea_intermediate")).to_numpy()
        r = m[ref].to_numpy(float)
        zb = cats["bulletin"]["depth"].to_numpy(float)
        rows = {}
        for name, code in (("hypoDD catalogue", "hdd_code"), ("GrowClust3D catalogue", "gc_code")):
            z = cats[name]["depth"].to_numpy(float)
            for sub, mm in (("every event", sel), ("code 0 only", sel & (ev[code] == 0).to_numpy())):
                v = boot_verdict(np.abs(zb[mm] - r[mm]) - np.abs(z[mm] - r[mm]), rng)
                rows[f"{name}, {sub}"] = {"events": int(mm.sum()), "median_minus_ref_km": round(float(np.median(z[mm] - r[mm])), 2),
                                          "median_abs_km": round(float(np.median(np.abs(z[mm] - r[mm]))), 2),
                                          "bulletin_median_minus_ref_km": round(float(np.median(zb[mm] - r[mm])), 2),
                                          "bulletin_median_abs_km": round(float(np.median(np.abs(zb[mm] - r[mm]))), 2),
                                          "verdict": v["verdict"], "median_d_km": v.get("median"), "ci95_km": v.get("ci95")}
        out[ref] = rows
    return out


def explosion_check(ev, cats, isc, rng, known_only=False):
    from scipy.cluster.hierarchy import fcluster, linkage
    m = pd.read_csv(isc / "matched.csv", dtype={"event_id": str}).set_index("event_id").reindex(ev.index)
    x = m[m["explosion_types"].notna()]
    if known_only:
        x = x[x["explosion_types"].str.split(",").apply(lambda t: any(s.startswith("k") for s in t))]
    o = pd.read_csv(isc / "isc_origins_parsed.csv", low_memory=False)
    o = o[o["author"].isin(["KRSZO", "BEO"])].assign(pref=lambda d: (d["author"] != "KRSZO").astype(int))
    o = o.sort_values(["isc_event", "pref"]).drop_duplicates("isc_event").set_index("isc_event")
    x = x[x["isc_event"].isin(o.index)]
    proj = C.region().proj()
    ox, oy = proj(o.loc[x["isc_event"], "longitude"].to_numpy(), o.loc[x["isc_event"], "latitude"].to_numpy())
    grp = fcluster(linkage(np.c_[ox, oy], method="single"), t=5.0, criterion="distance")
    sizes = pd.Series(grp).value_counts()
    gid = pd.Series(grp, index=x.index)
    gid = gid[gid.map(sizes) >= 5]
    out = {"explosions": int(m["explosion_types"].notna().sum()), "known_only": known_only,
           "types": x["explosion_types"].value_counts().to_dict(), "located_by_krszo_or_beo": int(len(x)),
           "groups_of_5_or_more": int(gid.nunique()), "events_in_groups": int(len(gid))}

    def spread(name, ids):
        L = cats[name].loc[ids]
        px, py = proj(L["longitude"].to_numpy(), L["latitude"].to_numpy())
        return np.hypot(px - np.median(px), py - np.median(py))

    for name, code in (("hypoDD catalogue", "hdd_code"), ("GrowClust3D catalogue", "gc_code")):
        d, depth_b, depth_c, ngroups, sb, sc, ncl = [], [], [], 0, [], [], []
        for g, ids in gid.groupby(gid).groups.items():
            ids = [i for i in ids if ev.loc[i, code] == 0]
            if len(ids) < 3:
                continue
            ngroups += 1
            sb.append(spread("bulletin", ids))
            sc.append(spread(name, ids))
            d.append(sb[-1] - sc[-1])
            ncl.append(int(ev.loc[ids, "cluster"].nunique()))           # GrowClust3D clusters the group's events fall in
            depth_b.append(cats["bulletin"].loc[ids, "depth"].to_numpy())
            depth_c.append(cats[name].loc[ids, "depth"].to_numpy())
        d = np.concatenate(d) if d else np.array([])
        v = boot_verdict(d, rng)
        db = np.concatenate(depth_b) if depth_b else np.array([np.nan])
        dc = np.concatenate(depth_c) if depth_c else np.array([np.nan])
        out[name] = {"groups_with_3_or_more_code_0": ngroups, "events": v["n"], "verdict": v["verdict"],
                     "median_d_km": v.get("median"), "ci95_km": v.get("ci95"),
                     "share_catalogue_better": v.get("share_catalogue_better"),
                     "median_spread_bulletin_km": round(float(np.median(np.concatenate(sb))), 2) if sb else None,
                     "median_spread_catalogue_km": round(float(np.median(np.concatenate(sc))), 2) if sc else None,
                     "growclust3d_clusters_per_group": ncl if name.startswith("GrowClust3D") else None,
                     "median_depth_bulletin_km": round(float(np.median(db)), 2), "median_depth_catalogue_km": round(float(np.median(dc)), 2),
                     "share_depth_le_2km_bulletin": round(float(np.mean(db <= 2)), 3), "share_depth_le_2km_catalogue": round(float(np.mean(dc <= 2)), 3)}
    return out


def shapes(ev, locs, fm_path):
    proj = C.region().proj()
    both = ev["hdd0"] & ev["gc0"]
    cl = ev.loc[both, "cluster"].dropna()
    n = cl.value_counts()
    rows = []
    for c in n.index[n >= 20]:
        ids = cl.index[cl == c]
        r = {"cluster": int(c), "events": int(len(ids)), "region": ev.loc[ids, "region"].mode()[0]}
        for name, L in locs.items():
            P = L.loc[ids]
            x, y = proj(P["longitude"].to_numpy(), P["latitude"].to_numpy())
            xyz = np.c_[x, y, P["depth"].to_numpy()]
            w = np.linalg.eigvalsh(np.cov(xyz.T))
            nn = np.empty(len(xyz))
            for i0 in range(0, len(xyz), 500):                    # nearest event, in blocks (largest cluster ~3,000)
                dd = np.sqrt(((xyz[i0:i0 + 500, None, :] - xyz[None, :, :]) ** 2).sum(-1))
                dd[np.arange(dd.shape[0]), np.arange(i0, i0 + dd.shape[0])] = np.inf
                nn[i0:i0 + 500] = dd.min(1)
            r[f"thickness_km_{name}"] = round(float(np.sqrt(max(w[0], 0))), 3)
            r[f"nn_median_km_{name}"] = round(float(np.median(nn)), 3)
        rows.append(r)
    sh = pd.DataFrame(rows)
    fm = pd.read_csv(fm_path, dtype={"event_id": str})
    good = fm.loc[fm["unc_deg"] < 25, "event_id"]
    good = good[good.isin(ev.index)]
    big = set(n.index[n >= 30])
    with_fm = ev.loc[good, "cluster"].dropna()
    with_fm = with_fm[with_fm.isin(big)]
    fmc = {"mechanisms_unc_lt_25": int(len(good)), "clusters_30_or_more": len(big),
           "clusters_30_or_more_with_such_a_mechanism": int(with_fm.nunique()),
           "their_regions": ev.loc[with_fm.index].groupby(with_fm)["region"].agg(lambda s: s.mode()[0]).value_counts().to_dict()}
    return sh, fmc


def figure(units, ev, locs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    comps = ["hypoDD vs bulletin, held-out links", "GrowClust3D without the sites vs bulletin, held-out links"]
    titles = ["hypoDD (not held out)", "GrowClust3D without the sites (held out)"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True)
    b = locs["bulletin"]
    for ax, comp, ttl, lab in zip(axs, comps, titles, "ab"):
        ax.scatter(b["longitude"], b["latitude"], s=0.3, c="#333333", lw=0, rasterized=True, zorder=3)
        u = units[(units["comparison"] == comp) & units["unit"].str.startswith("cell ")]
        for _, r in u.iterrows():
            lon0, lat0 = map(float, r["unit"][5:].split(","))
            ax.add_patch(Rectangle((lon0, lat0), CELL_DEG, CELL_DEG, fc=VERDICT_COLOR[r["verdict"]], ec="#555555",
                                   lw=0.4, alpha=0.7, zorder=2))
        ax.set_xlim(20.0, 30.0)
        ax.set_ylim(43.5, 48.5)
        ax.set_aspect(1 / np.cos(np.radians(46.0)))
        ax.set_xlabel("Longitude (°E)")
        ax.text(-0.02, 1.02, f"({lab}) {ttl}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel("Latitude (°N)")
    fig.legend(handles=[Patch(fc=c, ec="#555555", label=k.capitalize()) for k, c in VERDICT_COLOR.items()],
               loc="outside lower center", ncol=4, fontsize=7, frameon=False)
    fig.savefig(path, dpi=200)


def score(isc, fm_path):
    rng = np.random.default_rng(0)
    ev, locs, cats = load()
    raw_depth = cats["bulletin"]["depth"].to_numpy(float)
    info, table = F.table_of(RUN)
    o_in, _, _ = F.input_origins(info)
    lk = pd.read_csv(RUN / "links.csv.gz", dtype={"event_a": str, "event_b": str})
    linked = set(lk["event_a"]) | set(lk["event_b"])

    cover = {}
    for r in ("all", *REGIONS):
        m = np.ones(len(ev), bool) if r == "all" else (ev["region"] == r).to_numpy()
        e = ev[m]
        cover[r] = {"events": int(m.sum()), "fixed_bulletin_depth": int(e["fixed"].sum()),
                    "hypoDD_catalogue_codes": {int(k): int(v) for k, v in e["hdd_code"].value_counts().sort_index().items()},
                    "GrowClust3D_catalogue_codes": {int(k): int(v) for k, v in e["gc_code"].value_counts().sort_index().items()},
                    "fixed_depth_with_code_0": {"hypoDD": int((e["fixed"] & e["hdd0"]).sum()), "GrowClust3D": int((e["fixed"] & e["gc0"]).sum())},
                    "events_with_links": int(e.index.isin(linked).sum())}
    print(json.dumps({"coverage": cover}, indent=1))

    rows = F.residuals(F.cc_rows(lk, o_in), locs, table)
    bull = locs["bulletin"]
    fp = pair_frame(fit_pairs(rows, list(locs)), ev, bull)
    hp, hg, hinfo, n_links = holdout_pairs(lk, o_in, locs, table, ev, raw_depth)
    hp, hg = pair_frame(hp, ev, bull), pair_frame(hg, ev, bull)
    units = judge(fp, {"hypoDD vs bulletin, fit": ("hypoDD", "hdd0"), "GrowClust3D vs bulletin, fit": ("GrowClust3D", "gc0"),
                       "start vs bulletin, fit": ("start", np.ones(len(fp), bool))}, rng)
    units += judge(hp, {"hypoDD vs bulletin, held-out links": ("hypoDD", "hdd0"),
                        "start vs bulletin, held-out links": ("start", np.ones(len(hp), bool))}, rng, by_cell=True)
    units += judge(hg, {"GrowClust3D without the sites vs bulletin, held-out links": ("GrowClust3D, held out", np.ones(len(hg), bool))},
                   rng, by_cell=True)
    h2 = hg.assign(bulletin=hg["hypoDD"])                    # GrowClust3D held out against hypoDD on the same pairs
    for r in judge(h2, {"GrowClust3D without the sites vs hypoDD, held-out links": ("GrowClust3D, held out", "hdd0")}, rng):
        r["note"] = "the 'bulletin' columns hold hypoDD here"
        units.append(r)
    units = pd.DataFrame(units)
    absolute = {"isc_depth": isc_check(ev, cats, isc, rng), "explosions": explosion_check(ev, cats, isc, rng),
                "explosions_known_only": explosion_check(ev, cats, isc, rng, known_only=True)}
    sh, fmc = shapes(ev, locs, fm_path)
    desc = {"clusters": int(len(sh))}
    for reg, g in sh.groupby("region"):
        desc[reg] = {"clusters": int(len(g)), **{f"median_{k}": round(float(g[k].median()), 3) for k in g.columns if k.startswith(("thickness", "nn_"))}}

    OUT.mkdir(parents=True, exist_ok=True)
    cells = units[units["unit"].str.startswith("cell ")]
    report = {"coverage": cover, "holdout_folds": hinfo, "fit_pairs": int(len(fp)), "holdout_links": n_links,
              "holdout_pairs": int(len(hp)), "holdout_pairs_growclust3d_kept": int(len(hg)),
              "units": units[~units["unit"].str.startswith("cell ")].to_dict("records"),
              "cells": {c: g["verdict"].value_counts().to_dict() for c, g in cells.groupby("comparison")},
              "absolute": absolute, "shape_description": desc, "focal_mechanisms": fmc,
              "settings": {"folds": K, "min_pairs": MIN_N, "min_events": MIN_EVENTS, "neighbour_km": NEIGHBOUR_KM, "bootstrap": NBOOT, "seed": 0, "cell_deg": CELL_DEG}}
    C.write_json(OUT / "check.json", report)
    units.to_csv(OUT / "units.csv", index=False)
    sh.to_csv(OUT / "shapes.csv", index=False)
    pd.concat([fp.assign(test="fit"), hp.assign(test="held out"), hg.assign(test="held out, GrowClust3D runs kept both")]).to_csv(OUT / "pairs.csv.gz", index=False, float_format="%.5f")
    figure(units, ev, locs, OUT / "geometry_check.png")
    print(json.dumps({k: report[k] for k in ("holdout_folds", "fit_pairs", "holdout_links", "holdout_pairs", "holdout_pairs_growclust3d_kept", "cells", "absolute", "shape_description", "focal_mechanisms")}, indent=1))
    show = units[~units["unit"].str.startswith("cell ") & ~units["unit"].str.contains("bulletin depth")]
    print(show[["comparison", "unit", "pairs", "events", "verdict", "median_d_s", "ci95_s", "share_catalogue_better",
                "median_abs_bulletin_s", "median_abs_catalogue_s"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["folds", "score"])
    ap.add_argument("--isc", default=str(LOCAL / "adloc3d" / "outputs" / "isc_check"))
    ap.add_argument("--fm", default=str(LOCAL / "rose_first_motion" / "fm" / "fm_edrp90_pick.csv"))
    a = ap.parse_args()
    if a.what == "folds":
        folds()
    else:
        score(Path(a.isc), Path(a.fm))


if __name__ == "__main__":
    main()
