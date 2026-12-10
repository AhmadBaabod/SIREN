"""Tests for the Phase 4 Sensor-Network Smart Route Advisor. The forecaster is mocked: no model inference needed
(except the one integration test that checks how ``predict_traffic`` is called, which is also mocked).

Run from smart_route_advisor/:   python -m pytest tests/test_route_advisor.py -v
"""
import copy
import json
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, route_advisor as ra  # noqa: E402

MPH = 0.44704
N = config.N_SENSORS


# ----------------------------------------------------------------------------- tiny test network
# ids are 1000 + model_index so a wrong id->index mapping is visible:   A(0) -> B(1) -> D(3)   and   A(0) -> C(2) -> D(3)
#   A->B 1000 m, B->D 1000 m  (via B: 2000 m);   A->C 1200 m, C->D 1200 m (via C: 2400 m);   X(4) isolated, Y(5) -> A only.
def sid(i):
    return 1000 + i


def make_graph():
    G = nx.DiGraph()
    for i in range(6):
        G.add_node(sid(i), model_index=i)
    for u, v, d in [(0, 1, 1000.0), (1, 3, 1000.0), (0, 2, 1200.0), (2, 3, 1200.0), (5, 0, 500.0)]:
        G.add_edge(sid(u), sid(v), distance_m=d)
    return G


def speeds(**by_index):
    """(207,) speeds, 50 mph everywhere, overridden by index: speeds(i1=20)."""
    s = np.full(N, 50.0)
    for k, v in by_index.items():
        s[int(k[1:])] = v
    return s


def window_with_last(last_row):
    w = np.full((12, N), 50.0)
    w[-1] = last_row
    return w


def run(G, origin, dest, observed=None, predicted=None, horizon=15, **kw):
    observed = speeds() if observed is None else observed
    predicted = speeds() if predicted is None else predicted
    return ra.recommend_route(sid(origin) if origin is not None and origin < 10 else origin,
                              sid(dest) if dest is not None and dest < 10 else dest,
                              window_with_last(observed), "2012-06-18 17:00", horizon,
                              forecaster=lambda w, t, h: predicted, G=G, **kw)


# ------------------------------------------------------------------------------ travel time, units
def test_mph_to_mps_constant_is_exact():
    assert ra.MPH_TO_MPS == 0.44704                       # 1609.344 m / 3600 s


def test_edge_travel_time_unit_conversion():
    # 1609.344 m (one mile) at 60 mph takes exactly 60 seconds
    assert ra.edge_travel_time_s(1609.344, 60, 60) == pytest.approx(60.0)
    # 1000 m at 30 mph = 1000 / (30 * 0.44704) = 74.565 s
    assert ra.edge_travel_time_s(1000.0, 30, 30) == pytest.approx(1000 / (30 * MPH))


def test_edge_speed_is_the_harmonic_mean_of_the_end_speeds():
    assert ra.edge_speed_mph(60, 20) == pytest.approx(30.0)            # 2 / (1/60 + 1/20)
    # half the distance at each speed gives the same time
    d = 1000.0
    t = (d / 2) / (60 * MPH) + (d / 2) / (20 * MPH)
    assert ra.edge_travel_time_s(d, 60, 20) == pytest.approx(t)


def test_route_times_add_up_edge_by_edge():
    r = run(make_graph(), 0, 3, predicted=speeds(i0=40, i1=40, i3=40))
    m = r["mtgnn"]
    assert m["status"] == "ok" and m["route"] == [sid(0), sid(1), sid(3)]
    assert m["distance_m"] == pytest.approx(2000.0)
    expected_s = 1000 / (40 * MPH) + 1000 / (40 * MPH)
    assert m["estimated_time_min"] == pytest.approx(expected_s / 60)
    assert sum(e["time_s"] for e in m["edge_details"]) == pytest.approx(expected_s)
    assert all(e["speed_mph"] == pytest.approx(40.0) for e in m["edge_details"])


def test_travel_time_is_never_computed_from_an_invalid_speed():
    for bad in (0.0, -5.0, float("nan"), float("inf"), 0.5, 130.0):
        with pytest.raises(ValueError):
            ra.edge_travel_time_s(1000.0, bad, 50.0)
        with pytest.raises(ValueError):
            ra.edge_travel_time_s(1000.0, 50.0, bad)
    for bad_d in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            ra.edge_travel_time_s(bad_d, 50, 50)


@pytest.mark.parametrize("v,ok", [(1.0, True), (35.5, True), (120.0, True), (0, False), (-0.0, False), (-3, False),
                                  (0.99, False), (120.01, False), (float("nan"), False), (float("inf"), False),
                                  (float("-inf"), False), (None, False), ("fast", False)])
def test_classify_speed(v, ok):
    assert (ra.classify_speed(v) is None) == ok


# --------------------------------------------------------------------------------- valid requests
def test_valid_origin_and_destination_returns_the_shortest_time_route():
    G = make_graph()
    r = run(G, 0, 3)                                       # equal speeds: via B is shorter (2000 m vs 2400 m)
    assert r["status"] == "ok" and r["route"] == [sid(0), sid(1), sid(3)]
    assert r["comparison"]["route_changed"] is False


def test_slow_sensor_makes_the_other_route_faster_and_the_change_is_reported():
    G = make_graph()
    # MTGNN predicts a jam at B (index 1): via B = 2000 m at ~ (50 and 5 mph); via C = 2400 m at 50 mph
    r = run(G, 0, 3, observed=speeds(), predicted=speeds(i1=5))
    assert r["baseline"]["route"] == [sid(0), sid(1), sid(3)]
    assert r["mtgnn"]["route"] == [sid(0), sid(2), sid(3)]
    c = r["comparison"]
    assert c["route_changed"] is True
    assert c["distance_difference_m"] == pytest.approx(400.0)
    assert c["time_saved_min_under_mtgnn_speeds"] > 0                    # baseline route is slow under the forecast
    assert r["route"] == r["mtgnn"]["route"]                             # top level = the smart route


def test_baseline_uses_observed_speeds_and_mtgnn_uses_the_forecast():
    G = make_graph()
    r = run(G, 0, 3, observed=speeds(i1=5), predicted=speeds())          # jam observed now, gone in the forecast
    assert r["baseline"]["route"] == [sid(0), sid(2), sid(3)]
    assert r["mtgnn"]["route"] == [sid(0), sid(1), sid(3)]


def test_no_forced_change_when_both_agree():
    r = run(make_graph(), 0, 3, observed=speeds(i3=30), predicted=speeds(i3=30))
    assert r["comparison"]["route_changed"] is False
    assert r["comparison"]["time_difference_min"] == pytest.approx(0.0)


def test_comparison_scores_both_routes_under_the_same_mtgnn_speeds():
    r = run(make_graph(), 0, 3, predicted=speeds(i1=5))
    c = r["comparison"]
    b_under, m_under = c["baseline_route_under_mtgnn_speeds"], c["mtgnn_route_under_mtgnn_speeds"]
    assert m_under["estimated_time_min"] == pytest.approx(r["mtgnn"]["estimated_time_min"])
    assert b_under["distance_m"] == pytest.approx(r["baseline"]["distance_m"])
    assert c["time_saved_min_under_mtgnn_speeds"] == pytest.approx(b_under["estimated_time_min"] - m_under["estimated_time_min"])


# ---------------------------------------------------------------------------------- invalid input
@pytest.mark.parametrize("bad", [999, -1, 0, "773869", None, 1.5, True])
def test_unknown_or_malformed_sensor_id_is_rejected(bad):
    with pytest.raises(ra.RouteAdvisorError, match="unknown origin"):
        ra.recommend_route(bad, sid(3), window_with_last(speeds()), "2012-06-18 17:00", G=make_graph(),
                           forecaster=lambda *a: speeds())
    with pytest.raises(ra.RouteAdvisorError, match="unknown destination"):
        ra.recommend_route(sid(0), bad, window_with_last(speeds()), "2012-06-18 17:00", G=make_graph(),
                           forecaster=lambda *a: speeds())


def test_numpy_integer_ids_are_accepted():
    r = ra.recommend_route(np.int64(sid(0)), np.int32(sid(3)), window_with_last(speeds()), "2012-06-18 17:00",
                           G=make_graph(), forecaster=lambda *a: speeds())
    assert r["status"] == "ok"


@pytest.mark.parametrize("h", [0, 7, 65, -15])
def test_bad_horizon_is_rejected(h):
    with pytest.raises(ValueError):
        run(make_graph(), 0, 3, horizon=h)


@pytest.mark.parametrize("shape", [(11, N), (12, N - 1), (N,)])
def test_bad_window_shape_is_rejected(shape):
    with pytest.raises(ra.RouteAdvisorError, match="window"):
        ra.recommend_route(sid(0), sid(3), np.zeros(shape), "2012-06-18 17:00", G=make_graph(),
                           forecaster=lambda *a: speeds())


def test_bad_graph_name_is_rejected():
    with pytest.raises(ra.RouteAdvisorError):
        ra.build_graph("osm")


def test_forecast_with_wrong_shape_is_rejected():
    with pytest.raises(ra.RouteAdvisorError, match="forecast"):
        ra.recommend_route(sid(0), sid(3), window_with_last(speeds()), "2012-06-18 17:00", G=make_graph(),
                           forecaster=lambda *a: np.ones(10))


# ------------------------------------------------------------------------------- origin == destination
def test_origin_equals_destination_is_a_zero_length_trip_without_forecasting():
    called = []
    r = ra.recommend_route(sid(2), sid(2), window_with_last(speeds()), "2012-06-18 17:00", G=make_graph(),
                           forecaster=lambda *a: called.append(1) or speeds())
    assert r["status"] == "same_sensor" and r["route"] == [sid(2)]
    assert r["distance_m"] == 0.0 and r["estimated_time_min"] == 0.0 and r["edge_details"] == []
    assert r["comparison"]["route_changed"] is False
    assert not called                                                    # nothing to forecast


# ------------------------------------------------------------------------------ disconnected / no path
def test_no_directed_path_is_reported_not_raised():
    G = make_graph()
    r = run(G, 3, 0)                                       # D has no outgoing edges
    assert r["status"] == "no_route" and r["route"] is None
    assert r["baseline"]["status"] == r["mtgnn"]["status"] == "no_route"
    assert "no directed path" in r["mtgnn"]["reason"]
    assert r["comparison"]["route_changed"] is None


def test_isolated_sensor_has_no_route():
    r = run(make_graph(), 0, 4)
    assert r["status"] == "no_route"


def test_direction_matters():
    assert run(make_graph(), 5, 3)["status"] == "ok"       # Y -> A -> ... -> D
    assert run(make_graph(), 3, 5)["status"] == "no_route"


# ---------------------------------------------------------------------- zero / negative / missing speeds
@pytest.mark.parametrize("bad", [0.0, -12.0, float("nan"), float("inf"), 0.3])
def test_invalid_predicted_speed_excludes_its_edges_and_is_reported(bad):
    r = run(make_graph(), 0, 3, predicted=speeds(i1=bad))              # B unusable -> must go through C
    m = r["mtgnn"]
    assert m["status"] == "ok" and m["route"] == [sid(0), sid(2), sid(3)]
    assert [s["sensor_id"] for s in m["invalid_sensors"]] == [sid(1)]
    assert m["invalid_sensors"][0]["reason"]
    assert m["excluded_edges"] == 2 and m["usable_edges"] == 3 and m["total_edges"] == 5
    assert all(e["from"] != sid(1) and e["to"] != sid(1) for e in m["edge_details"])
    assert all(math.isfinite(e["time_s"]) and e["speed_mph"] > 0 for e in m["edge_details"])   # nothing substituted


def test_reasons_distinguish_zero_negative_and_nan():
    r0 = run(make_graph(), 0, 3, predicted=speeds(i1=0.0))["mtgnn"]["invalid_sensors"][0]["reason"]
    rn = run(make_graph(), 0, 3, predicted=speeds(i1=-4.0))["mtgnn"]["invalid_sensors"][0]["reason"]
    rf = run(make_graph(), 0, 3, predicted=speeds(i1=float("nan")))["mtgnn"]["invalid_sensors"][0]["reason"]
    assert "zero" in r0 and rn == "negative" and rf == "nan"


def test_zero_observed_reading_is_missing_and_excluded_for_the_baseline_only():
    r = run(make_graph(), 0, 3, observed=speeds(i1=0.0), predicted=speeds())
    assert r["baseline"]["route"] == [sid(0), sid(2), sid(3)]
    assert r["baseline"]["invalid_sensors"][0]["sensor_id"] == sid(1)
    assert r["mtgnn"]["invalid_sensors"] == [] and r["mtgnn"]["route"] == [sid(0), sid(1), sid(3)]
    assert r["comparison"]["route_changed"] is True


def test_invalid_speeds_that_cut_every_path_give_no_route_with_a_reason():
    r = run(make_graph(), 0, 3, predicted=speeds(i1=0.0, i2=-1.0))
    assert r["status"] == "no_route" and r["mtgnn"]["status"] == "no_route"
    assert r["mtgnn"]["usable_edges"] == 1                              # only Y->A is left
    assert r["route"] is None and r["distance_m"] is None and r["edge_details"] == []
    assert r["baseline"]["status"] == "ok"                              # the baseline still routes
    assert r["comparison"]["route_changed"] is None and r["comparison"]["time_difference_min"] is None


def test_invalid_speed_at_the_origin_is_named_in_the_reason():
    r = run(make_graph(), 0, 3, predicted=speeds(i0=0.0))
    assert r["status"] == "no_route" and "origin or destination" in r["mtgnn"]["reason"]


def test_all_zero_forecast_never_divides_by_zero():
    r = run(make_graph(), 0, 3, predicted=np.zeros(N))
    assert r["status"] == "no_route" and r["mtgnn"]["usable_edges"] == 0


def test_weighted_graph_does_not_modify_the_distance_graph():
    G = make_graph()
    before = copy.deepcopy(nx.to_dict_of_dicts(G))
    run(G, 0, 3, predicted=speeds(i1=0.0))
    assert nx.to_dict_of_dicts(G) == before


# --------------------------------------------------------------- sensor id -> model index mapping
def test_forecast_values_are_looked_up_by_model_index_not_by_sensor_id():
    G = make_graph()
    # id 1001 has model_index 1. A speed placed at INDEX 1 must slow edges touching sensor 1001 - and nothing else.
    r = run(G, 0, 3, predicted=speeds(i1=5))
    e = {(x["from"], x["to"]): x for x in r["baseline"]["edge_details"]}
    jam = {(sid(0), sid(1)), (sid(1), sid(3))}
    slow_in_pred = {(u, v) for u, v, d in ra.weighted_graph(G, speeds(i1=5))[0].edges(data=True) if d["speed_mph"] < 20}
    assert slow_in_pred == jam and e                                    # the jam is on the edges of sensor id 1001 only


def test_real_sensor_table_maps_every_id_to_a_unique_index():
    s = ra.load_sensors()
    assert len(s) == N and sorted(s["model_index"]) == list(range(N)) and s["sensor_id"].is_unique
    G = ra.build_graph("all_pairs")
    for row in s.itertuples():
        assert G.nodes[int(row.sensor_id)]["model_index"] == int(row.model_index)


def test_real_graph_uses_the_forecast_value_of_the_right_sensor():
    G = ra.build_graph("forecast")
    s = ra.load_sensors().set_index("sensor_id")["model_index"]
    u, v, d = next(iter(G.edges(data="distance_m")))
    pred = np.full(N, 40.0)
    pred[s[u]] = 20.0                                                   # only the source sensor is slow
    H, _ = ra.weighted_graph(G, pred)
    assert H[u][v]["speed_mph"] == pytest.approx(ra.edge_speed_mph(20.0, 40.0))
    assert H[u][v]["time_s"] == pytest.approx(d / (ra.edge_speed_mph(20.0, 40.0) * MPH))


# ------------------------------------------------------------------------------------- real graphs
def test_default_graph_is_the_forecast_pair_graph_and_the_other_is_all_pairs():
    assert ra.DEFAULT_GRAPH == "forecast"
    f, a = ra.build_graph("forecast"), ra.build_graph("all_pairs")
    assert (f.number_of_edges(), a.number_of_edges()) == (1515, 11546)
    assert f.number_of_nodes() == a.number_of_nodes() == N
    assert set(f.edges) <= set(a.edges)
    assert all(f[u][v]["distance_m"] == a[u][v]["distance_m"] for u, v in f.edges)   # same distances, fewer edges


def test_phase2_connectivity_numbers_still_hold_for_the_routing_graphs():
    a, f = ra.build_graph("all_pairs"), ra.build_graph("forecast")
    assert nx.number_strongly_connected_components(a) == 2
    assert nx.number_strongly_connected_components(f) == 13
    assert a.in_degree(717804) == 0 and a.out_degree(717804) == 8


def test_real_graph_route_with_constant_speeds_is_the_distance_shortest_path():
    G = ra.build_graph("forecast")
    ids = sorted(G)
    o, d = ids[0], next(x for x in ids[1:] if nx.has_path(G, ids[0], x))
    r = ra.recommend_route(o, d, np.full((12, N), 40.0), "2012-06-18 17:00", G=G, forecaster=lambda *a: np.full(N, 40.0))
    want = nx.dijkstra_path(G, o, d, weight="distance_m")
    assert r["route"] == want and r["comparison"]["route_changed"] is False
    assert r["distance_m"] == pytest.approx(nx.dijkstra_path_length(G, o, d, weight="distance_m"))


def test_no_route_on_the_real_default_graph_is_reported():
    G = ra.build_graph("forecast")
    a = ra.build_graph("all_pairs")
    pair = next(((u, v) for u in sorted(G) for v in sorted(G) if u != v and not nx.has_path(G, u, v) and nx.has_path(a, u, v)), None)
    assert pair, "expected at least one pair routable only on the all-pairs graph"
    kw = dict(window=np.full((12, N), 40.0), last_timestamp="2012-06-18 17:00", forecaster=lambda *x: np.full(N, 40.0))
    assert ra.recommend_route(*pair, graph="forecast", **kw)["status"] == "no_route"
    assert ra.recommend_route(*pair, graph="all_pairs", **kw)["status"] == "ok"


# ------------------------------------------------------------------------- structure, determinism
TOP_KEYS = {"schema", "title", "status", "origin", "destination", "horizon_minutes", "graph", "forecast_model",
            "last_timestamp", "route", "distance_m", "estimated_time_min", "edge_details", "baseline", "mtgnn",
            "comparison", "limitations"}
EDGE_KEYS = {"from", "to", "distance_m", "speed_mph", "time_s"}
CMP_KEYS = {"route_changed", "distance_difference_m", "time_difference_min", "baseline_route_under_mtgnn_speeds",
            "mtgnn_route_under_mtgnn_speeds", "time_saved_min_under_mtgnn_speeds"}


def test_result_structure_and_json_serialisable():
    r = run(make_graph(), 0, 3, predicted=speeds(i1=5))
    assert set(r) == TOP_KEYS and r["schema"] == 1
    assert (r["origin"], r["destination"], r["horizon_minutes"], r["graph"]) == (sid(0), sid(3), 15, "forecast")
    assert set(r["comparison"]) == CMP_KEYS
    for side in ("baseline", "mtgnn"):
        assert {"status", "reason", "route", "hops", "distance_m", "estimated_time_min", "edge_details",
                "speed_source", "invalid_sensors", "excluded_edges", "usable_edges", "total_edges"} <= set(r[side])
        assert all(set(e) == EDGE_KEYS for e in r[side]["edge_details"])
        assert r[side]["hops"] == len(r[side]["edge_details"]) == len(r[side]["route"]) - 1
    assert r["route"][0] == sid(0) and r["route"][-1] == sid(3)
    assert [(e["from"], e["to"]) for e in r["edge_details"]] == list(zip(r["route"][:-1], r["route"][1:]))
    assert r["distance_m"] == pytest.approx(sum(e["distance_m"] for e in r["edge_details"]))
    assert all(isinstance(x, int) for x in r["route"])
    json.dumps(r)                                                       # app-friendly: plain types only
    assert any("not GPS" in s for s in r["limitations"])


def test_result_structure_for_failures_has_the_same_keys():
    for r in (run(make_graph(), 3, 0), run(make_graph(), 2, 2)):
        assert set(r) == TOP_KEYS and set(r["comparison"]) == CMP_KEYS
        json.dumps(r)


def test_deterministic_for_identical_input():
    G, p = make_graph(), speeds(i1=7, i2=33)
    assert json.dumps(run(G, 0, 3, predicted=p), sort_keys=True) == json.dumps(run(G, 0, 3, predicted=p), sort_keys=True)


def test_deterministic_on_the_real_graph_with_mtgnn_forecast_function_called_twice(monkeypatch):
    rng = np.random.default_rng(0)
    pred = rng.uniform(15, 70, N)
    calls = []
    monkeypatch.setattr(ra, "predict_traffic", lambda w, t, horizon_minutes=None, model=None: calls.append(horizon_minutes) or pred)
    w = rng.uniform(15, 70, (12, N))
    a = ra.recommend_route(760650, 773916, w, "2012-06-18 17:00", 30)
    b = ra.recommend_route(760650, 773916, w, "2012-06-18 17:00", 30)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert calls == [30, 30]                                            # the existing predict_traffic API, with the horizon


def test_recommend_route_passes_window_timestamp_and_model_to_predict_traffic(monkeypatch):
    seen = {}

    def fake(window, ts, horizon_minutes=None, model=None):
        seen.update(window=window, ts=ts, h=horizon_minutes, model=model)
        return np.full(N, 45.0)

    monkeypatch.setattr(ra, "predict_traffic", fake)
    w = np.full((12, N), 45.0)
    r = ra.recommend_route(760650, 773916, w, "2012-06-18 17:00", 15)
    assert seen["h"] == 15 and seen["model"] is None and pd.Timestamp(seen["ts"]) == pd.Timestamp("2012-06-18 17:00")
    assert seen["window"].shape == (12, N)
    assert r["forecast_model"] == config.DEFAULT_MODEL == "mtgnn"        # default = the selected model


def test_default_model_is_the_validation_selected_one():
    sel = config.RESULTS_DIR / "selection.json"
    assert json.load(open(sel))["selected"] == config.DEFAULT_MODEL


def test_forecast_graph_edges_are_short_enough_for_one_speed_per_edge():
    f, a = ra.build_graph("forecast"), ra.build_graph("all_pairs")
    fm = max(d for *_, d in f.edges(data="distance_m"))
    am = np.mean([d for *_, d in a.edges(data="distance_m")])
    assert fm < 4000 and np.mean([d for *_, d in f.edges(data="distance_m")]) < am / 2     # the stated reason for the default
