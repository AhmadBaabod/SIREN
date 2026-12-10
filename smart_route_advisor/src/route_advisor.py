"""Sensor-Network Smart Route Advisor (Phase 4).

A routing DEMONSTRATION on the METR-LA sensor network. It is NOT GPS navigation: nodes are the 207 loop
sensors, edges are "network distance between two sensors" pairs, and a route is an ordered list of sensors.
There are no streets, intersections, turn rules or street geometry, and trips can only start and end at a sensor.

Pipeline
    window (12, 207 mph) + last_timestamp
      -> baseline speeds : the newest observed row of the window (no model)
      -> MTGNN speeds    : ``forecasting.predict_traffic(..., horizon_minutes=h)``  (existing API, default model)
      -> edge travel time = distance / speed  (see ``edge_travel_time_s``)
      -> NetworkX Dijkstra on travel time, once per speed source
      -> structured comparison (``recommend_route``)

Graph choice (see ``DEFAULT_GRAPH``)
    * ``"forecast"`` (default): the 1,515 directed pairs of the forecasting graph (``in_forecast_graph`` in edges.csv),
      each at most ~3.9 km (mean 2.6 km). Short edges matter because one edge gets ONE speed, built from its two
      end sensors; a 7 km edge (mean of the all-pairs graph) can step over slow sensors it never measures. Cost: less
      connectivity (13 strongly connected components; ~93.8% of ordered pairs have a path), so some trips have
      no route. That is reported explicitly (``status = "no_route"``), never patched.
    * ``"all_pairs"``: all 11,546 pairs (2 components, ~99.5% reachable). Available through ``graph="all_pairs"``
      for trips the default graph cannot connect. Nothing is discarded from the data files; the graph is chosen at call time.

Speed policy (``classify_speed``) - nothing is substituted
    A speed is VALID when finite and ``MIN_VALID_SPEED_MPH <= v <= MAX_VALID_SPEED_MPH`` (1 and 120 mph).
    Zero is METR-LA's "no reading" marker; negative, NaN and inf are model/input failures; values under 1 mph are
    treated as invalid because they would give absurd travel times (1 mph and 0.1 mph are not told apart by the
    sensors' accuracy). An edge is EXCLUDED when either end sensor has an invalid speed. Exclusions are counted
    and listed in the result (``excluded_edges``, ``invalid_sensors``); if they leave no path the status is
    ``"no_route"`` with the reason. No fallback speed is ever invented.

Edge speed and units
    v_edge = harmonic mean of the two end-sensor speeds (half the distance at each speed: the mean that makes
    the time exact under that assumption).  time_s = distance_m / (v_edge_mph * 0.44704).  1 mph = 0.44704 m/s exactly.
    One horizon (default 15 min) is applied to the whole route; speeds are not advanced along the trip.
    Distances are in meters by INFERENCE (not documented upstream, see graph_validation_report.md section 3).

Baseline
    ``baseline`` = the last observed row of the window (the reading at ``last_timestamp``), treated as "current
    traffic" by a router that has no forecast. Readings of 0 are missing -> invalid by the policy above. It is a
    real, measured input, not an invented speed. Both routes use identical cost formulas; only the speed source differs.
    Because the routes are scored with different speeds, the result also scores BOTH routes under the MTGNN
    speeds (``comparison.*_under_mtgnn_speeds``) - the only like-for-like time comparison. That number is a
    forecast-based estimate, not a measured travel time. The set of usable edges can differ between the two speed
    sources (different invalid sensors), so a changed route is not always caused by traffic.
"""
from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from . import config
from .forecasting import predict_traffic

MPH_TO_MPS = 0.44704
MIN_VALID_SPEED_MPH = 1.0
MAX_VALID_SPEED_MPH = 120.0
DEFAULT_GRAPH = "forecast"
GRAPHS = ("forecast", "all_pairs")
PROCESSED = config.ROOT / "data" / "processed"
LIMITATIONS = ("Sensor-network demonstration, not GPS or turn-by-turn navigation; no street geometry.",
               "Edges are sensor-to-sensor distance pairs (meters inferred, not documented), not road segments.",
               "One speed per edge (harmonic mean of its two end sensors), one horizon for the whole route.")


class RouteAdvisorError(ValueError):
    """Invalid request: unknown sensor, bad horizon, bad window."""


# ----------------------------------------------------------------------------------------- data
def load_sensors(path: Path | str = PROCESSED / "sensors.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def load_edges(path: Path | str = PROCESSED / "edges.csv") -> pd.DataFrame:
    return pd.read_csv(path)


_GRAPH_CACHE: dict = {}


def build_graph(graph: str = DEFAULT_GRAPH, edges: pd.DataFrame | None = None,
                sensors: pd.DataFrame | None = None) -> nx.DiGraph:
    """Distance graph (edge attr ``distance_m``; node attr ``model_index``). Cached for the default files only."""
    if graph not in GRAPHS:
        raise RouteAdvisorError(f"graph must be one of {GRAPHS}, got {graph!r}")
    cacheable = edges is None and sensors is None
    if cacheable and graph in _GRAPH_CACHE:
        return _GRAPH_CACHE[graph]
    from .graph_builder import build_routing_digraph          # Phase 2 builder, reused unchanged
    G = build_routing_digraph(load_edges() if edges is None else edges,
                              load_sensors() if sensors is None else sensors,
                              only_forecast_edges=(graph == "forecast"))
    if cacheable:
        _GRAPH_CACHE[graph] = G
    return G


# ------------------------------------------------------------------------------- travel time
def classify_speed(v) -> str | None:
    """None when the speed is usable, otherwise the reason it is not."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "not a number"
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf"
    if v < 0:
        return "negative"
    if v == 0:
        return "zero (missing reading)"
    if v < MIN_VALID_SPEED_MPH:
        return f"below {MIN_VALID_SPEED_MPH} mph"
    if v > MAX_VALID_SPEED_MPH:
        return f"above {MAX_VALID_SPEED_MPH} mph"
    return None


def edge_speed_mph(v_from: float, v_to: float) -> float:
    """Harmonic mean of the two (valid) end-sensor speeds."""
    return 2.0 / (1.0 / v_from + 1.0 / v_to)


def edge_travel_time_s(distance_m: float, v_from_mph: float, v_to_mph: float) -> float:
    """Seconds to cover ``distance_m`` meters; speeds in mph. Raises ValueError for invalid input (never divides by 0)."""
    for v in (v_from_mph, v_to_mph):
        why = classify_speed(v)
        if why:
            raise ValueError(f"invalid speed {v!r}: {why}")
    if not (math.isfinite(distance_m) and distance_m > 0):
        raise ValueError(f"invalid distance {distance_m!r}")
    return distance_m / (edge_speed_mph(v_from_mph, v_to_mph) * MPH_TO_MPS)


def weighted_graph(G: nx.DiGraph, speeds_by_index: np.ndarray) -> tuple[nx.DiGraph, dict]:
    """Copy of G whose edges carry ``time_s`` and ``speed_mph``; unusable edges are left out and counted."""
    speeds = np.asarray(speeds_by_index, dtype=float)
    reasons = {int(i): classify_speed(speeds[i]) for i in range(len(speeds))}
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    excluded = 0
    for u, v, d in G.edges(data="distance_m"):
        iu, iv = G.nodes[u]["model_index"], G.nodes[v]["model_index"]
        if reasons[iu] or reasons[iv]:
            excluded += 1
            continue
        s = edge_speed_mph(speeds[iu], speeds[iv])
        H.add_edge(u, v, distance_m=float(d), speed_mph=s, time_s=float(d) / (s * MPH_TO_MPS))
    bad = sorted((G_id for G_id in G if reasons[G.nodes[G_id]["model_index"]]))
    info = {"invalid_sensors": [{"sensor_id": int(s), "reason": reasons[G.nodes[s]["model_index"]]} for s in bad],
            "excluded_edges": excluded, "usable_edges": H.number_of_edges(), "total_edges": G.number_of_edges()}
    return H, info


def _route_details(H: nx.DiGraph, path: list[int]) -> dict:
    edges = []
    for u, v in zip(path[:-1], path[1:]):
        d = H[u][v]
        edges.append({"from": int(u), "to": int(v), "distance_m": d["distance_m"],
                      "speed_mph": d["speed_mph"], "time_s": d["time_s"]})
    return {"route": [int(p) for p in path], "hops": len(edges),
            "distance_m": float(sum(e["distance_m"] for e in edges)),
            "estimated_time_min": float(sum(e["time_s"] for e in edges)) / 60.0, "edge_details": edges}


def _score_path(H: nx.DiGraph, path: list[int]) -> dict | None:
    """Time/distance of a given path under another weighted graph, or None if one of its edges is unusable there."""
    if any(not H.has_edge(u, v) for u, v in zip(path[:-1], path[1:])):
        return None
    d = _route_details(H, path)
    return {"distance_m": d["distance_m"], "estimated_time_min": d["estimated_time_min"]}


def find_route(H: nx.DiGraph, origin: int, destination: int) -> dict | None:
    """Fastest path on a time-weighted graph, or None when no path exists. Ties: NetworkX's deterministic Dijkstra."""
    try:
        path = nx.dijkstra_path(H, origin, destination, weight="time_s")
    except nx.NetworkXNoPath:
        return None
    return _route_details(H, path)


# ------------------------------------------------------------------------------------ public API
def _check_sensor(G: nx.DiGraph, sensor, role: str) -> int:
    if isinstance(sensor, bool) or not isinstance(sensor, (int, np.integer)) or int(sensor) not in G:
        raise RouteAdvisorError(f"unknown {role} sensor id {sensor!r}: not one of the {G.number_of_nodes()} METR-LA sensors")
    return int(sensor)


def recommend_route(origin_sensor: int, destination_sensor: int, window, last_timestamp,
                    horizon_minutes: int = 15, graph: str = DEFAULT_GRAPH, model=None, forecaster=None,
                    G: nx.DiGraph | None = None) -> dict:
    """Baseline vs MTGNN route between two sensors.

    window          (12, 207) speeds in mph, oldest row first, columns in ``sensors.csv`` ``model_index`` order, 0 = missing
    last_timestamp  time of the newest window row
    horizon_minutes one of 5, 10, ..., 60
    graph           "forecast" (default) or "all_pairs", see module docstring
    model           optional model/name passed to ``predict_traffic`` (default: the selected MTGNN)
    forecaster      testing hook: callable ``(window, last_timestamp, horizon_minutes) -> (207,)`` replacing predict_traffic
    G               testing hook: a prebuilt distance graph (nodes need ``model_index``)

    Raises RouteAdvisorError for an unknown sensor id, a bad horizon or a bad window. A trip that simply has no path
    returns ``status = "no_route"`` for the affected method(s) with a reason; it does not raise.

    Returns a dict (schema version 1):
      schema, title, status ("ok" | "no_route" | "same_sensor"), origin, destination, horizon_minutes, graph,
      forecast_model, last_timestamp,
      route, distance_m, estimated_time_min, edge_details      <- the MTGNN (smart) route, top level for app use
      baseline / mtgnn : {status, reason, route, hops, distance_m, estimated_time_min, edge_details,
                          speed_source, invalid_sensors, excluded_edges, usable_edges, total_edges}
      comparison       : {route_changed, distance_difference_m, time_difference_min (mtgnn - baseline, each under its
                          own speeds), baseline_route_under_mtgnn_speeds, mtgnn_route_under_mtgnn_speeds,
                          time_saved_min_under_mtgnn_speeds}  (None where a side has no route)
      limitations
    """
    G = build_graph(graph) if G is None else G
    o, d = _check_sensor(G, origin_sensor, "origin"), _check_sensor(G, destination_sensor, "destination")
    horizon_minutes = int(horizon_minutes) if float(horizon_minutes).is_integer() else horizon_minutes
    config.minutes_to_index(horizon_minutes)                        # raises ValueError for anything but 5, 10 .. 60
    w = np.asarray(window, dtype=float)
    if w.shape != (config.SEQ_IN, config.N_SENSORS):
        raise RouteAdvisorError(f"window must have shape ({config.SEQ_IN}, {config.N_SENSORS}), got {w.shape}")

    out = {"schema": 1, "title": "SIREN Sensor-Network Smart Route Advisor", "origin": o, "destination": d,
           "horizon_minutes": horizon_minutes, "graph": graph, "last_timestamp": str(pd.Timestamp(last_timestamp)),
           "forecast_model": ("custom forecaster" if forecaster is not None else model if isinstance(model, str)
                              else config.DEFAULT_MODEL if model is None else type(model).__name__),
           "limitations": list(LIMITATIONS)}
    if o == d:
        trivial = {"status": "same_sensor", "reason": "origin equals destination", "route": [o], "hops": 0,
                   "distance_m": 0.0, "estimated_time_min": 0.0, "edge_details": []}
        out.update(status="same_sensor", route=[o], distance_m=0.0, estimated_time_min=0.0, edge_details=[],
                   baseline=dict(trivial), mtgnn=dict(trivial),
                   comparison={"route_changed": False, "distance_difference_m": 0.0, "time_difference_min": 0.0,
                               "baseline_route_under_mtgnn_speeds": None, "mtgnn_route_under_mtgnn_speeds": None,
                               "time_saved_min_under_mtgnn_speeds": 0.0})
        return out

    if forecaster is None:
        predicted = predict_traffic(w, last_timestamp, horizon_minutes=horizon_minutes, model=model)
    else:
        predicted = forecaster(w, last_timestamp, horizon_minutes)
    predicted = np.asarray(predicted, dtype=float)
    if predicted.shape != (config.N_SENSORS,):
        raise RouteAdvisorError(f"forecast must have shape ({config.N_SENSORS},), got {predicted.shape}")
    observed = w[-1]

    results, graphs = {}, {}
    for name, speeds, source in (("baseline", observed, f"latest observed row of the window (reading at {out['last_timestamp']})"),
                                 ("mtgnn", predicted, f"MTGNN forecast at +{horizon_minutes} min")):
        H, info = weighted_graph(G, speeds)
        graphs[name] = H
        r = find_route(H, o, d)
        base = {"speed_source": source, **info}
        if r is None:
            why = ("origin or destination sensor has an invalid speed" if any(
                s["sensor_id"] in (o, d) for s in info["invalid_sensors"]) else
                   f"no directed path on the '{graph}' graph with the {info['usable_edges']} usable edges")
            results[name] = {"status": "no_route", "reason": why, **base}
        else:
            results[name] = {"status": "ok", "reason": None, **r, **base}
    b, m = results["baseline"], results["mtgnn"]
    out.update(baseline=b, mtgnn=m)

    if m["status"] == "ok":
        out.update(route=m["route"], distance_m=m["distance_m"], estimated_time_min=m["estimated_time_min"],
                   edge_details=m["edge_details"])
    else:
        out.update(route=None, distance_m=None, estimated_time_min=None, edge_details=[])
    out["status"] = "ok" if m["status"] == "ok" else "no_route"

    cmp = {"route_changed": None, "distance_difference_m": None, "time_difference_min": None,
           "baseline_route_under_mtgnn_speeds": None, "mtgnn_route_under_mtgnn_speeds": None,
           "time_saved_min_under_mtgnn_speeds": None}
    if b["status"] == "ok" and m["status"] == "ok":
        cmp["route_changed"] = b["route"] != m["route"]
        cmp["distance_difference_m"] = m["distance_m"] - b["distance_m"]
        cmp["time_difference_min"] = m["estimated_time_min"] - b["estimated_time_min"]
        cmp["baseline_route_under_mtgnn_speeds"] = _score_path(graphs["mtgnn"], b["route"])
        cmp["mtgnn_route_under_mtgnn_speeds"] = _score_path(graphs["mtgnn"], m["route"])
        if cmp["baseline_route_under_mtgnn_speeds"]:
            cmp["time_saved_min_under_mtgnn_speeds"] = (cmp["baseline_route_under_mtgnn_speeds"]["estimated_time_min"]
                                                        - m["estimated_time_min"])
    elif m["status"] == "ok":
        cmp["route_changed"] = None                                 # no baseline route to compare with
    out["comparison"] = cmp
    return out
