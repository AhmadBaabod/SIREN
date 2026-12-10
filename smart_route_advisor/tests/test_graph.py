"""Tests for Phase 2: sensors.csv, edges.csv and src/graph_builder.py.

Run from smart_route_advisor/:   python -m pytest tests/test_graph.py -v

Three groups:
  * synthetic: tiny hand-made tables, need no data files at all;
  * deliverables: the committed data/processed/sensors.csv and edges.csv;
  * raw-data cross-checks: compare against the official DCRNN files in data/raw/
    (skipped, with a reason, if those have not been downloaded: run `python -m src.graph_builder`).
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import graph_builder as gb  # noqa: E402

PROCESSED = gb.PROCESSED_DIR
RAW = gb.RAW_DIR
needs_raw = pytest.mark.skipif(
    not all((RAW / n).is_file() for n in ("graph_sensor_locations.csv", "adj_mx.pkl", "METR-LA.zip")),
    reason="raw files missing: run `python -m src.graph_builder` once to download them")


# ------------------------------------------------------------------------------------- synthetic
def tiny_sensors():
    return pd.DataFrame({"sensor_id": [10, 20, 30], "latitude": [34.0, 34.1, 34.2],
                         "longitude": [-118.3, -118.3, -118.3], "model_index": [0, 1, 2]})


def tiny_dist(extra=None):
    rows = [(10, 10, 0.0), (10, 20, 1000.0), (20, 10, 1200.0), (20, 30, 2000.0),
            (10, 99, 500.0), (99, 10, 500.0)]            # sensor 99 is not a METR-LA sensor
    rows += extra or []
    return pd.DataFrame(rows, columns=["from", "to", "cost"])


def test_build_edges_drops_self_loops_and_foreign_sensors_keeps_meters():
    e = gb.build_edges(tiny_dist(), tiny_sensors())
    assert list(zip(e.source_sensor, e.target_sensor)) == [(10, 20), (20, 10), (20, 30)]
    assert list(e.distance_m) == [1000.0, 1200.0, 2000.0]                 # copied unchanged
    assert set(e.edge_type) == {gb.EDGE_TYPE} and set(e.source) == {gb.SOURCE_LABEL}
    assert not e.in_forecast_graph.any()                                  # no adjacency given -> flag False


def test_build_edges_flags_pairs_present_in_forecast_adjacency():
    A = np.zeros((3, 3))
    A[0, 1] = 0.5                                                          # only 10 -> 20
    e = gb.build_edges(tiny_dist(), tiny_sensors(), A)
    assert e.set_index(["source_sensor", "target_sensor"]).in_forecast_graph.to_dict() == {
        (10, 20): True, (20, 10): False, (20, 30): False}


def test_build_edges_raises_on_duplicates_instead_of_dropping_them():
    with pytest.raises(ValueError, match="duplicate"):
        gb.build_edges(tiny_dist([(10, 20, 1001.0)]), tiny_sensors())


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_build_edges_raises_on_invalid_distance(bad):
    with pytest.raises(ValueError, match="distance"):
        gb.build_edges(tiny_dist([(30, 10, bad)]), tiny_sensors())


def test_routing_graph_keeps_sensor_without_edges_as_a_node():
    s = tiny_sensors()
    s.loc[len(s)] = [40, 34.3, -118.3, 3]                                  # sensor 40 has no distance rows
    G = gb.build_routing_digraph(gb.build_edges(tiny_dist(), s), s)
    assert 40 in G and G.degree(40) == 0 and G.number_of_nodes() == 4
    assert G[10][20]["distance_m"] == 1000.0


def test_graph_summary_components_and_reachable_pairs():
    G = nx.DiGraph()
    G.add_nodes_from([1, 2, 3, 4])
    G.add_edges_from([(1, 2), (2, 3)])                                     # 1 -> 2 -> 3, and 4 alone
    s = gb.graph_summary(G)
    assert (s["weak_components"], s["strong_components"]) == (2, 4)
    assert s["isolated_nodes"] == [4]
    assert s["reachable_pairs"] == 3 and s["ordered_pairs"] == 12          # 1->2, 1->3, 2->3


def test_graph_summary_one_way_pair_is_not_strongly_connected():
    G = nx.DiGraph([(1, 2)])
    assert gb.graph_summary(G)["strong_components"] == 2
    G.add_edge(2, 1)
    assert gb.graph_summary(G)["strong_components"] == 1


def test_shortest_distance_shape_detects_a_real_shortcut():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(1, 2, 1000.0), (2, 3, 1000.0), (1, 3, 5000.0)], weight="distance_m")
    sh = gb.shortest_distance_shape(G)
    assert sh["edges_beaten_over_tol"] == 1 and sh["saving_max"] == pytest.approx(0.6)   # 5000 -> 2000


def test_haversine_one_degree_of_latitude_is_about_111_km():
    d = gb.haversine_m(np.array([34.0]), np.array([-118.0]), np.array([35.0]), np.array([-118.0]))[0]
    assert d == pytest.approx(111195, rel=1e-3)


def test_audit_counts_self_loops_duplicates_and_foreign_rows():
    dist = tiny_dist([(10, 20, 1000.0)])                                   # a duplicate of an existing row
    a = gb.audit_distance_file(dist, tiny_sensors())
    assert a["duplicate_from_to_rows"] == 1
    assert a["self_loop_rows"] == 1 and a["self_loop_rows_in_207"] == 1
    assert a["rows_dropped_other_sensors"] == 2 and a["metr_la_sensors_missing"] == [30] * 0
    assert a["sensors_in_file"] == 4 and a["metr_la_sensors_found"] == 3


def write_locations(tmp_path, ids, index=None):
    index = list(range(len(ids))) if index is None else index
    p = tmp_path / "loc.csv"
    pd.DataFrame({"index": index, "sensor_id": ids, "latitude": 34.0, "longitude": -118.0}).to_csv(p, index=False)
    return p


def test_load_sensor_locations_accepts_a_valid_file(tmp_path):
    df = gb.load_sensor_locations(write_locations(tmp_path, list(range(1000, 1000 + gb.N_SENSORS))))
    assert len(df) == gb.N_SENSORS and list(df.model_index) == list(range(gb.N_SENSORS))


@pytest.mark.parametrize("case", ["too_few", "duplicate_id", "bad_index"])
def test_load_sensor_locations_rejects_bad_files(tmp_path, case):
    ids = list(range(1000, 1000 + gb.N_SENSORS))
    if case == "too_few":
        path = write_locations(tmp_path, ids[:-1])
    elif case == "duplicate_id":
        ids[5] = ids[4]
        path = write_locations(tmp_path, ids)
    else:
        idx = list(range(gb.N_SENSORS)); idx[3], idx[4] = idx[4], idx[3]
        path = write_locations(tmp_path, ids, idx)
    with pytest.raises(ValueError):
        gb.load_sensor_locations(path)


def test_ensure_raw_refuses_a_file_that_does_not_match_the_pinned_hash(tmp_path):
    (tmp_path / "adj_mx.pkl").write_bytes(b"not the real file")
    with pytest.raises(RuntimeError, match="sha256"):
        gb.ensure_raw("adj_mx.pkl", raw_dir=tmp_path)


def test_load_model_adjacency_refuses_to_unpickle_an_unverified_file(tmp_path):
    bad = tmp_path / "adj_mx.pkl"
    bad.write_bytes(b"not the real file")
    with pytest.raises(RuntimeError, match="sha256"):
        gb.load_model_adjacency(bad)


# ----------------------------------------------------------------------------------- deliverables
@pytest.fixture(scope="module")
def sensors():
    return pd.read_csv(PROCESSED / "sensors.csv")


@pytest.fixture(scope="module")
def edges():
    return pd.read_csv(PROCESSED / "edges.csv")


def test_sensors_csv_has_207_unique_sensors_with_required_columns(sensors):
    assert list(sensors.columns) == ["sensor_id", "latitude", "longitude", "model_index"]
    assert len(sensors) == 207 and sensors.sensor_id.is_unique
    assert sensors[["latitude", "longitude"]].notna().all().all()


def test_sensors_model_index_is_row_position(sensors):
    assert list(sensors.model_index) == list(range(207))


def test_sensor_coordinates_are_in_the_los_angeles_area(sensors):
    assert sensors.latitude.between(33.5, 34.5).all() and sensors.longitude.between(-119.0, -117.5).all()


def test_edges_csv_schema(edges):
    assert list(edges.columns) == ["source_sensor", "target_sensor", "distance_m", "source", "edge_type", "in_forecast_graph"]
    assert len(edges) == 11546
    assert set(edges.edge_type) == {gb.EDGE_TYPE} and set(edges.source) == {gb.SOURCE_LABEL}


def test_edges_have_no_self_loops_duplicates_or_invalid_distances(edges):
    assert (edges.source_sensor != edges.target_sensor).all()
    assert not edges.duplicated(["source_sensor", "target_sensor"]).any()
    assert np.isfinite(edges.distance_m).all() and (edges.distance_m > 0).all()
    assert edges.distance_m.max() < 20000                                  # meters, not millimetres or km-by-mistake


def test_every_edge_endpoint_is_a_known_sensor(sensors, edges):
    known = set(sensors.sensor_id)
    assert set(edges.source_sensor) <= known and set(edges.target_sensor) <= known
    assert set(edges.source_sensor) | set(edges.target_sensor) == known    # every sensor is represented


def test_forecast_pair_flag_count_is_1515(edges):
    assert int(edges.in_forecast_graph.sum()) == 1515                      # = off-diagonal non-zeros of adj_mx.pkl


def test_routing_graph_connectivity_snapshot(sensors, edges):
    """Regression snapshot of the numbers in graph_validation_report.md."""
    G = gb.build_routing_digraph(edges, sensors)
    s = gb.graph_summary(G)
    assert (s["nodes"], s["edges"]) == (207, 11546)
    assert s["weak_components"] == 1 and s["strong_components"] == 2
    assert s["outside_largest_strong"] == [717804]


def test_unreachable_destination_has_no_path(sensors, edges):
    """Sensor 717804 has outgoing but no incoming edges: it can be an origin, never a destination."""
    G = gb.build_routing_digraph(edges, sensors)
    other = int(sensors.sensor_id.iloc[0])
    assert not nx.has_path(G, other, 717804)
    assert nx.has_path(G, 717804, other)


def test_forecast_pairs_graph_leaves_sensor_717804_isolated(sensors, edges):
    G = gb.build_routing_digraph(edges, sensors, only_forecast_edges=True)
    assert 717804 in G and G.degree(717804) == 0
    assert not nx.has_path(G, int(sensors.sensor_id.iloc[0]), 717804)


# --------------------------------------------------------------------------- raw-data cross-checks
@needs_raw
def test_sensors_csv_equals_official_locations_file(sensors):
    raw = pd.read_csv(RAW / "graph_sensor_locations.csv")
    assert list(sensors.sensor_id) == list(raw.sensor_id)
    assert np.array_equal(sensors.latitude.to_numpy(), raw.latitude.to_numpy())      # exact, nothing modified
    assert np.array_equal(sensors.longitude.to_numpy(), raw.longitude.to_numpy())


@needs_raw
def test_sensor_order_matches_model_adjacency_order(sensors):
    ids, A = gb.load_model_adjacency()
    assert list(sensors.sensor_id) == ids and A.shape == (207, 207)


@needs_raw
def test_forecast_flag_matches_adjacency_cell_by_cell(sensors, edges):
    _, A = gb.load_model_adjacency()
    pos = {sid: i for i, sid in enumerate(sensors.sensor_id)}
    i, j = edges.source_sensor.map(pos).to_numpy(), edges.target_sensor.map(pos).to_numpy()
    assert np.array_equal(edges.in_forecast_graph.to_numpy(), A[i, j] > 0)
    flagged = np.zeros_like(A, dtype=bool)
    flagged[i[edges.in_forecast_graph.to_numpy()], j[edges.in_forecast_graph.to_numpy()]] = True
    assert np.array_equal(flagged, (A > 0) & ~np.eye(207, dtype=bool))               # no adjacency pair is missing


@needs_raw
def test_gaussian_adjacency_rederived_from_distances_matches_pickle(sensors, edges):
    _, A = gb.load_model_adjacency()
    assert np.allclose(gb.derive_forecast_adjacency(edges, sensors), A, atol=1e-6)


@needs_raw
def test_pickle_and_notebook_adjacency_agree_up_to_float32_rounding():
    _, A = gb.load_model_adjacency()
    Z = gb.load_adjacency_from_zip()
    assert Z.shape == A.shape and np.array_equal(Z > 0, A > 0)
    assert np.abs(Z - A).max() < 1e-6
