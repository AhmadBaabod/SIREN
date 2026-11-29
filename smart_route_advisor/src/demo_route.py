"""Demo of the Sensor-Network Smart Route Advisor on the restored METR-LA data and the selected MTGNN.

    python -m src.demo_route                                  # default: one test-split window, one seeded sensor pair
    python -m src.demo_route --origin 773869 --destination 767541 --window-end "2012-06-18 17:00" --horizon 15
    python -m src.demo_route --survey 5 --pairs 100           # statistics over 5 windows x 100 random pairs

Nothing is invented: speeds come from METR-LA, forecasts from the saved MTGNN, routes from NetworkX. Sensor-network
demonstration only, not GPS navigation. Realized speeds (the data 'future') are used ONLY to look back at the
result; they never enter a route decision.
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import pandas as pd

from . import config
from . import data_loader as dl
from .forecasting import predict_traffic
from .route_advisor import (GRAPHS, DEFAULT_GRAPH, LIMITATIONS, build_graph, recommend_route, weighted_graph,
                            RouteAdvisorError)

DEFAULT_WINDOW_END = "2012-06-18 17:00"        # a Monday evening rush hour inside the TEST split (chosen once, before running)
SEED = 0


def window_at(data: np.ndarray, stamps: pd.DatetimeIndex, end) -> tuple[int, np.ndarray]:
    t = int(stamps.get_loc(pd.Timestamp(end)))
    if t < config.SEQ_IN - 1 or t + config.SEQ_OUT >= len(data):
        raise SystemExit(f"window ending {end} needs 11 steps before and 12 after it inside the data")
    return t, data[t - config.SEQ_IN + 1:t + 1, :, 0]


def pick_pair(G, window, seed: int = SEED, min_hops: int = 3):
    """Seeded random sensor pair for which the MTGNN route has at least ``min_hops`` hops. Chosen by hop count only,
    never by whether the baseline and MTGNN routes differ."""
    rng = random.Random(seed)
    ids = sorted(G)
    for _ in range(2000):
        o, d = rng.sample(ids, 2)
        r = recommend_route(o, d, window, "2012-01-01", forecaster=lambda *_: np.full(config.N_SENSORS, 40.0), G=G)
        if r["status"] == "ok" and r["mtgnn"]["hops"] >= min_hops:
            return o, d
    raise SystemExit("no suitable demo pair found")


def fmt_route(r: dict) -> str:
    if r["status"] != "ok":
        return f"no route ({r['reason']})"
    return " -> ".join(str(s) for s in r["route"]) + f"   [{r['hops']} hops]"


def print_comparison(res: dict) -> None:
    b, m, c = res["baseline"], res["mtgnn"], res["comparison"]
    print("SIREN - Sensor-Network Smart Route Advisor")
    print("(sensor-network demonstration: not GPS, not turn-by-turn, no street geometry)\n")
    print(f"Origin:      {res['origin']}\nDestination: {res['destination']}")
    print(f"Window ends: {res['last_timestamp']}   horizon: +{res['horizon_minutes']} min   graph: {res['graph']}   model: {res['forecast_model']}\n")
    print(f"Baseline route ({b['speed_source']}):\n  {fmt_route(b)}")
    print(f"MTGNN route ({m['speed_source']}):\n  {fmt_route(m)}\n")
    if b["status"] == "ok" and m["status"] == "ok":
        print(f"Baseline distance: {b['distance_m']:.0f} m")
        print(f"MTGNN distance:    {m['distance_m']:.0f} m\n")
        print(f"Baseline estimated time (baseline speeds): {b['estimated_time_min']:.2f} min")
        print(f"MTGNN estimated time (MTGNN speeds):       {m['estimated_time_min']:.2f} min")
        print(f"Time difference (MTGNN - baseline, each under its own speeds): {c['time_difference_min']:+.2f} min")
        bu = c["baseline_route_under_mtgnn_speeds"]
        if bu:
            print(f"Baseline route scored with MTGNN speeds:   {bu['estimated_time_min']:.2f} min "
                  f"-> time saved by the MTGNN route: {c['time_saved_min_under_mtgnn_speeds']:+.2f} min")
        else:
            print("Baseline route cannot be scored with MTGNN speeds (one of its edges is unusable there).")
        print(f"\nRoute changed: {'Yes' if c['route_changed'] else 'No'}")
    else:
        print("Comparison not available: at least one method found no route (see reasons above).")
    for tag, r in (("baseline", b), ("mtgnn", m)):
        if r.get("invalid_sensors"):
            print(f"  [{tag}] {len(r['invalid_sensors'])} sensors with an unusable speed, {r['excluded_edges']} of "
                  f"{r['total_edges']} edges excluded: {[s['sensor_id'] for s in r['invalid_sensors']][:8]}"
                  f"{'...' if len(r['invalid_sensors']) > 8 else ''}")
    print("\nMTGNN route, edge by edge (distance, speed assigned to the edge, time):")
    for e in m.get("edge_details", []):
        print(f"  {e['from']} -> {e['to']}: {e['distance_m']:.0f} m at {e['speed_mph']:.1f} mph = {e['time_s']:.0f} s")
    print("\nLimitations:\n  " + "\n  ".join(LIMITATIONS))


def realized_minutes(G, path, speeds) -> float | None:
    H, _ = weighted_graph(G, speeds)
    if any(not H.has_edge(u, v) for u, v in zip(path[:-1], path[1:])):
        return None
    return sum(H[u][v]["time_s"] for u, v in zip(path[:-1], path[1:])) / 60


def survey(data, stamps, G, n_windows: int, n_pairs: int, horizon: int, graph: str) -> None:
    """Statistics over test-split weekday windows (07:00-19:00) and seeded random pairs. Reports facts, no tuning."""
    st = dl.split_starts(len(data))["test"]
    ok = [int(t) for t in st if stamps[t].weekday() < 5 and 7 <= stamps[t].hour < 19 and stamps[t].minute == 0 and t + 12 < len(data)]
    rng = random.Random(SEED)
    wins = sorted(rng.sample(ok, n_windows))
    ids = sorted(G)
    tot = routable = changed = scored = realized_cmp = mtgnn_faster = baseline_faster = tie = 0
    saved, real_diff = [], []
    for t in wins:
        w = data[t - 11:t + 1, :, 0]
        pred = predict_traffic(w, stamps[t], horizon_minutes=horizon)
        actual = data[t + config.minutes_to_step(horizon), :, 0]
        for _ in range(n_pairs):
            o, d = rng.sample(ids, 2)
            tot += 1
            r = recommend_route(o, d, w, stamps[t], horizon, graph=graph, G=G, forecaster=lambda *_: pred)
            c = r["comparison"]
            if c["route_changed"] is None:
                continue
            routable += 1
            changed += bool(c["route_changed"])
            if c["time_saved_min_under_mtgnn_speeds"] is not None:
                scored += 1
                saved.append(c["time_saved_min_under_mtgnn_speeds"])
            if c["route_changed"]:
                rb, rm = realized_minutes(G, r["baseline"]["route"], actual), realized_minutes(G, r["mtgnn"]["route"], actual)
                if rb is not None and rm is not None:
                    realized_cmp += 1
                    real_diff.append(rb - rm)
                    mtgnn_faster += rm < rb - 1e-9
                    baseline_faster += rb < rm - 1e-9
                    tie += abs(rb - rm) <= 1e-9
    print(f"SURVEY  graph={graph}  horizon=+{horizon} min  {n_windows} test-split weekday windows x {n_pairs} random pairs")
    print(f"  pairs asked: {tot}; both methods found a route: {routable} ({100*routable/tot:.1f}%)")
    if routable:
        print(f"  routes that differ between baseline and MTGNN: {changed} ({100*changed/routable:.1f}% of routable pairs)")
    if saved:
        print(f"  baseline route scored with MTGNN speeds minus MTGNN route time (forecast-based): mean {np.mean(saved):.3f} min, "
              f"median {np.median(saved):.3f} min, max {np.max(saved):.2f} min over {scored} pairs")
    if realized_cmp:
        print(f"  Among {realized_cmp} changed routes scored with the speeds that were really recorded at +{horizon} min "
              f"(look-back only, valid speeds required): MTGNN route faster {mtgnn_faster}, baseline route faster {baseline_faster}, equal {tie}; "
              f"mean advantage of MTGNN route {np.mean(real_diff):+.3f} min")
    print("  These are sensor-network estimates on a handful of windows, not a proof of better real-world navigation.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origin", type=int)
    ap.add_argument("--destination", type=int)
    ap.add_argument("--window-end", default=DEFAULT_WINDOW_END, help="timestamp of the newest input row (5-min grid)")
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--graph", choices=GRAPHS, default=DEFAULT_GRAPH)
    ap.add_argument("--survey", type=int, default=0, metavar="N_WINDOWS", help="also print statistics over N windows")
    ap.add_argument("--pairs", type=int, default=100, help="random pairs per window for --survey")
    a = ap.parse_args()

    data = dl.load_metr_la()
    stamps = dl.metr_la_timestamps(len(data))
    t, window = window_at(data, stamps, a.window_end)
    G = build_graph(a.graph)
    o, d = a.origin, a.destination
    if o is None or d is None:
        o, d = pick_pair(G, window)
        print(f"(no pair given: seeded pick {o} -> {d}, chosen by hop count only, not by outcome)\n")
    try:
        res = recommend_route(o, d, window, stamps[t], a.horizon, graph=a.graph)
    except RouteAdvisorError as e:
        raise SystemExit(f"error: {e}")
    print_comparison(res)
    if a.survey:
        print()
        survey(data, stamps, G, a.survey, a.pairs, a.horizon, a.graph)


if __name__ == "__main__":
    main()
