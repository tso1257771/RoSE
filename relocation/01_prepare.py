"""Inputs of the relocation: sites, picks and seeds, from the release.

Sites: station codes with picks, inside the grid (common.BOX), except ADCR (2 picks), at their release
positions (rose/metadata*.csv). The set must equal sites.txt, which gives the order of the tables.
Picks: final_arrival at those sites, one per event, site and phase (rows whose code differs from the
STA of their stream are dropped, common.load_picks).
Seeds: the bulletin origin of every event (raw_*), with its depth class:
  vrancea_intermediate  raw depth >= 60 km inside 45.2-46.2 N, 25.9-27.2 E
  vrancea_crustal       raw depth < 60 km inside that box
  other_crustal         outside that box

Writes work/sites.csv, work/picks_input.csv, work/seeds.csv, work/alias_rows_dropped.csv,
work/prepare.json.
"""
import numpy as np

import common as C

VRANCEA = {"lat": (45.2, 46.2), "lon": (25.9, 27.2)}


def depth_class(lat, lon, dep):
    inside = lat.between(*VRANCEA["lat"]) & lon.between(*VRANCEA["lon"])
    return np.where(inside & (dep >= 60), "vrancea_intermediate",
                    np.where(inside, "vrancea_crustal", "other_crustal"))


def main():
    C.WORK.mkdir(parents=True, exist_ok=True)
    reg = C.region()
    picks, alias = C.load_picks()
    sta = C.release_stations()
    sta = sta[sta["station"].isin(picks["station"])].reset_index(drop=True)
    in_grid = C.stations_in_grid(sta, reg)
    cand = sta[in_grid & ~sta["station"].isin(C.SITES_LEFT_OUT)].set_index("station")
    order = [s for s in C.SITES_LIST.read_text().split("\n") if s and not s.startswith("#")]
    assert set(order) == set(cand.index) and len(order) == len(cand), \
        f"sites differ from sites.txt: {sorted(set(order) ^ set(cand.index))}"
    sites = cand.loc[order].reset_index()
    sites.to_csv(C.WORK / "sites.csv", index=False)

    n_all = len(picks)
    out_grid = picks[~picks["station"].isin(sta.loc[in_grid, "station"])]
    left_out = picks[picks["station"].isin(C.SITES_LEFT_OUT)]
    picks = picks[picks["station"].isin(sites["station"])].reset_index(drop=True)
    picks[["event_id", "station", "phase", "time", "pick_source"]].to_csv(
        C.WORK / "picks_input.csv", index=False, float_format="%.4f")
    alias.to_csv(C.WORK / "alias_rows_dropped.csv", index=False, float_format="%.4f")

    cat = C.load_catalog()
    seeds = C.seeds_raw(cat)
    seeds["year"] = cat["event_index"].str[:4].astype(int)
    seeds["depth_class"] = depth_class(seeds["latitude"], seeds["longitude"], seeds["depth"])
    seeds.to_csv(C.WORK / "seeds.csv", index=False, float_format="%.4f")

    info = {"release": str(C.RELEASE), "catalog_sha256": C.sha256(C.CATALOG), "picks_sha256": C.sha256(C.PICKS),
            "sites": len(sites), "picks_release": n_all + len(alias), "alias_rows_dropped": len(alias),
            "picks_outside_grid": len(out_grid), "picks_at_sites_left_out": len(left_out),
            "picks_input": len(picks), "events": len(seeds),
            "events_by_class": seeds["depth_class"].value_counts().to_dict()}
    C.write_json(C.WORK / "prepare.json", info)
    print(C.read_json(C.WORK / "prepare.json"))


if __name__ == "__main__":
    main()
