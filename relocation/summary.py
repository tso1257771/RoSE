"""The numbers of a relocation run, as a markdown table, from the files the steps wrote.

Writes summary.md (README.md quotes it) and prints it.
"""
import pandas as pd

import common as C


def n(v):
    return f"{int(v):,}"


def main():
    prep = C.read_json(C.WORK / "prepare.json")
    adl = C.read_json(C.WORK / "adloc.json")
    sts = C.read_json(C.WORK / "starts.json")
    dd = C.read_json(C.WORK / "hypodd.json")
    prod = C.read_json(C.WORK / "product.json")
    terms = pd.read_csv(C.OUT / "station_terms.csv")
    det = pd.read_csv(C.OUT / "catalog_details.csv", dtype={"event_index": str})
    hist = pd.read_csv(C.WORK / "station_terms_history.csv")
    c = dd["counts"]
    q = lambda s: f"{s.median():+.2f} s (middle half {s.quantile(.25):+.2f} to {s.quantile(.75):+.2f})"  # noqa: E731
    rows = [
        ("Events", n(prep["events"]) + " (" + ", ".join(f"{k} {n(v)}" for k, v in
                                                       sorted(prep["events_by_class"].items())) + ")"),
        ("Picks in the release", n(prep["picks_release"])),
        ("Picks used", f"{n(prep['picks_input'])} at {prep['sites']} sites (left out: {n(prep['alias_rows_dropped'])} "
                       f"whose code differs from their stream, {n(prep['picks_outside_grid'])} outside the grid, "
                       f"{n(prep['picks_at_sites_left_out'])} at ADCR)"),
        ("Travel-time tables", f"{adl['table_fingerprint']['file']}, sample SHA-1 "
                               f"{adl['table_fingerprint']['sha1_strided'][:12]}"),
        ("ADLoc, located", f"{n(adl['located_before'])} without terms, {n(adl['located_after'])} with terms"),
        ("Station terms", f"{len(terms)} sites; P {q(terms.p)}, S {q(terms.s)}"),
        ("Median rms, first and last round", f"{hist['median rms (s)'].iloc[0]:.3f} s, "
                                             f"{hist['median rms (s)'].iloc[-1]:.3f} s"),
        ("hypoDD starts", ", ".join(f"{k} {n(v)}" for k, v in sts["start"].items())
         + " (bulletin: " + ", ".join(f"{k} {n(v)}" for k, v in sts["reason"].items() if k != "relocated") + ")"),
        ("hypoDD", f"{n(dd['n_gate_and_inside'])} entered in {c['groups']} groups; {n(c['relocated'])} relocated, "
                   f"{n(c['not relocated'])} not relocated, {n(c['erh > 10 km'])} with erh > 10 km, "
                   f"{n(c['depth < 1 km'])} shallower than 1 km"),
        ("Crustal hypoDD results back to the bulletin", n(prod["reverted_after_hypodd"]["events"]) + " ("
         + ", ".join(f"{k} {n(v)}" for k, v in prod["reverted_after_hypodd"]["by_class"].items()) + ")"),
        ("Catalogue source", ", ".join(f"{k} {n(v)}" for k, v in prod["source"].items())),
        ("raw_depth_fixed", ", ".join(f"{k}: {n(v)}" for k, v in (prod["raw_depth_fixed"] or {}).items())
         or "not written"),
        ("hypoDD depth change from the start", f"median {prod['hypodd_depth_change_from_start_km']['median']:+.2f} km "
         f"(middle half {prod['hypodd_depth_change_from_start_km']['p25']:+.2f} to "
         f"{prod['hypodd_depth_change_from_start_km']['p75']:+.2f})"),
        ("Median TRes_MAE", f"{prod['TRes_MAE_median']['product']:.2f} s (release catalogue "
                            f"{prod['TRes_MAE_median']['input']:.2f} s)"),
        ("Picks with TRes", f"{n(prod['picks_with_tres'])} of {n(prod['picks'])}"),
        ("Vrancea intermediate events from hypoDD", n(((det.depth_class == "vrancea_intermediate")
                                                       & (det.source == "hypoDD")).sum())),
    ]
    # raw_depth_fixed enters no rule; this row shows where the fixed bulletin depths end up
    cat = pd.read_csv(C.OUT / "catalog.csv", dtype={"event_index": str},
                      usecols=lambda col: col in ("event_index", "raw_depth_fixed"))
    if "raw_depth_fixed" in cat:
        d = det.set_index("event_index")
        fx = d[cat.set_index("event_index").raw_depth_fixed.reindex(d.index) == 1]
        bul = fx[fx.source == "ROMPLUS"]
        why = bul.reason.where(bul.reverted_after_hypodd != True, "back after hypoDD")  # noqa: E712
        rows.append(("Events with raw_depth_fixed = 1, by source",
                     ", ".join(f"{k} {n(v)}" for k, v in fx.source.value_counts().items())
                     + " (ROMPLUS: " + ", ".join(f"{k} {n(v)}" for k, v in why.value_counts().items()) + ")"))
    text = "| Quantity | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows) + "\n"
    (C.OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
