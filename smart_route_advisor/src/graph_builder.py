"""Graph preparation for the SIREN route advisor (Student 4, Phase 2).

Two graphs are kept strictly separate:

* FORECASTING graph  = ``adj_mx.pkl`` / ``adj_mat.npy``. Gaussian-kernel weights in [0.1, 1].
  The forecasting models were trained with it. It is only read here, never changed.
* ROUTING graph      = ``distances_la_2012.csv`` (DCRNN). Pre-computed road-network distances
  in METERS between pairs of METR-LA sensors. This is what ``edges.csv`` is built from.

(The forecasting graph is itself a transformation of the routing distances; ``main`` re-derives it
from them as a check. That is why the two files are consistent, not why they may be mixed up.)

Run from the ``smart_route_advisor/`` folder::

    python -m src.graph_builder

It downloads the raw files into ``data/raw/`` (git-ignored), checks them, writes
``data/processed/sensors.csv``, ``data/processed/edges.csv`` and
``data/processed/graph_validation_report.md``. Inconsistencies are REPORTED, never silently fixed.
"""
from __future__ import annotations

import hashlib
import io
import pickle
import urllib.request
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # .../smart_route_advisor
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

N_SENSORS = 207
DCRNN = "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/"
# name -> (url, pinned sha256 or None). The hash is checked BEFORE the pickle is opened, so an
# upstream change is noticed instead of being unpickled blindly.
RAW_FILES = {
    "graph_sensor_locations.csv": (
        DCRNN + "graph_sensor_locations.csv",
        "eb8ea96e07358b45d0e4ba3b89c2673fa20c54af50150249e627389e749ade6f"),
    "adj_mx.pkl": (
        DCRNN + "adj_mx.pkl",
        "a35687c6e15aa228dc45027b0ed2a0ea0f4ec78f573deb992c595092d12f61b3"),
    "distances_la_2012.csv": (
        DCRNN + "distances_la_2012.csv",
        "a576a2a3e28dbb959be6da22688e24dd1b246b81264595e129147c256cd53de5"),
    # The forecasting notebook's own copy of the adjacency (adj_mat.npy lives inside this zip).
    # Not hash-pinned: the notebook may have fetched it from PyG's Box link instead of this mirror.
    "METR-LA.zip": (
        "https://raw.githubusercontent.com/FelixOpolka/STGCN-PyTorch/master/data/METR-LA.zip", None),
}

SOURCE_LABEL = "DCRNN distances_la_2012.csv"
EDGE_TYPE = "network_distance_pair"   # shortest road-network distance between two sensors, NOT one road segment
TRIANGLE_TOL = 1e-3   # a detour must be shorter by more than 0.1% to count as breaking the triangle inequality


# --------------------------------------------------------------------------------------- download
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw(name: str, raw_dir: Path = RAW_DIR) -> Path:
    """Return the path of a raw file, downloading it first if missing. Never overwrites an existing file."""
    url, expected = RAW_FILES[name]
    path = Path(raw_dir) / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(path)
    if expected is not None and sha256_of(path) != expected:
        raise RuntimeError(f"{name}: sha256 differs from the pinned value. Not using it; "
                           f"delete it to re-download, or investigate if upstream changed.")
    return path


# ------------------------------------------------------------------------------------------ loaders
def load_sensor_locations(path: Path | None = None) -> pd.DataFrame:
    """Official GPS table, in the file's own order. Coordinates are read, not modified.

    Returns columns: sensor_id (int), latitude, longitude, model_index (position 0..206).
    """
    path = Path(path) if path else ensure_raw("graph_sensor_locations.csv")
    df = pd.read_csv(path)
    need = {"index", "sensor_id", "latitude", "longitude"}
    if not need <= set(df.columns):
        raise ValueError(f"{path.name}: missing columns {sorted(need - set(df.columns))}")
    if len(df) != N_SENSORS:
        raise ValueError(f"expected {N_SENSORS} sensors, found {len(df)}")
    if df["sensor_id"].duplicated().any():
        raise ValueError("duplicate sensor_id in the locations file")
    if df[["latitude", "longitude"]].isna().any().any():
        raise ValueError("missing coordinates in the locations file")
    if not (df["index"].to_numpy() == np.arange(len(df))).all():
        raise ValueError("the file's own 'index' column is not 0..N-1 in row order")
    out = df.rename(columns={"index": "model_index"})
    return out[["sensor_id", "latitude", "longitude", "model_index"]].astype({"sensor_id": "int64"})


def load_model_adjacency(path: Path | None = None) -> tuple[list[int], np.ndarray]:
    """Forecasting graph from adj_mx.pkl: (sensor ids in model order, 207x207 Gaussian weights)."""
    path = Path(path) if path else ensure_raw("adj_mx.pkl")
    if Path(path).name in RAW_FILES and RAW_FILES[Path(path).name][1] is not None:
        if sha256_of(path) != RAW_FILES[Path(path).name][1]:
            raise RuntimeError("adj_mx.pkl does not match the pinned sha256; refusing to unpickle it")
    with open(path, "rb") as f:
        ids, id_to_idx, adj = pickle.load(f, encoding="latin1")   # py2-era pickle from the official repo
    ids = [int(i) for i in ids]
    by_text = {str(k): v for k, v in id_to_idx.items()}
    if any(by_text.get(str(i)) != k for k, i in enumerate(ids)):
        raise ValueError("adj_mx.pkl: its id->index map disagrees with its own id list")
    return ids, np.asarray(adj, dtype=np.float64)


def load_adjacency_from_zip(path: Path | None = None) -> np.ndarray:
    """adj_mat.npy exactly as the forecasting notebook's loader reads it (inside METR-LA.zip)."""
    path = Path(path) if path else ensure_raw("METR-LA.zip")
    with zipfile.ZipFile(path) as z:
        return np.load(io.BytesIO(z.read("adj_mat.npy")))


def load_road_distances(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else ensure_raw("distances_la_2012.csv")
    df = pd.read_csv(path)
    if list(df.columns) != ["from", "to", "cost"]:
        raise ValueError(f"unexpected columns in {Path(path).name}: {list(df.columns)}")
    return df


# ------------------------------------------------------------------------------------------- audit
def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Straight-line (great-circle) distance in meters."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(a))


def audit_distance_file(dist: pd.DataFrame, sensors: pd.DataFrame) -> dict:
    """Facts about the raw distance file. Nothing is changed; everything is counted."""
    ids = set(sensors["sensor_id"])
    ids_in_file = set(dist["from"]) | set(dist["to"])
    inside = dist["from"].isin(ids) & dist["to"].isin(ids)
    self_loop = dist["from"] == dist["to"]
    sub = dist[inside & ~self_loop]
    pos = sensors.set_index("sensor_id")
    hav = haversine_m(pos.loc[sub["from"], "latitude"].to_numpy(), pos.loc[sub["from"], "longitude"].to_numpy(),
                      pos.loc[sub["to"], "latitude"].to_numpy(), pos.loc[sub["to"], "longitude"].to_numpy())
    ratio = sub["cost"].to_numpy() / hav
    # asymmetry: compare each edge with its reverse edge (when the reverse exists)
    cost = {(a, b): c for a, b, c in zip(sub["from"], sub["to"], sub["cost"])}
    pairs = [(c, cost[(b, a)]) for (a, b), c in cost.items() if (b, a) in cost]
    fwd, rev = (np.array(x) for x in zip(*pairs)) if pairs else (np.array([]), np.array([]))
    return {
        "rows_total": len(dist), "sensors_in_file": len(ids_in_file),
        "metr_la_sensors_found": len(ids & ids_in_file), "metr_la_sensors_missing": sorted(ids - ids_in_file),
        "duplicate_from_to_rows": int(dist.duplicated(["from", "to"]).sum()),
        "self_loop_rows": int(self_loop.sum()), "self_loop_rows_nonzero_cost": int((self_loop & (dist["cost"] != 0)).sum()),
        "self_loop_rows_in_207": int((self_loop & inside).sum()),
        "nan_cost": int(dist["cost"].isna().sum()), "nonpositive_cost_offdiag_all": int(((dist["cost"] <= 0) & ~self_loop).sum()),
        "rows_within_207_nonself": len(sub), "rows_dropped_other_sensors": int((~inside).sum()),
        "possible_ordered_pairs": N_SENSORS * (N_SENSORS - 1),
        "cost_min": float(sub["cost"].min()), "cost_median": float(sub["cost"].median()), "cost_max": float(sub["cost"].max()),
        "ratio_min": float(ratio.min()), "ratio_median": float(np.median(ratio)), "ratio_lt_1": int((ratio < 1.0).sum()),
        "reverse_edge_exists": len(pairs), "reverse_identical": int(np.isclose(fwd, rev).sum()) if pairs else 0,
        "reverse_median_rel_diff": float(np.median(np.abs(fwd - rev) / np.maximum(fwd, rev))) if pairs else float("nan"),
    }


# ------------------------------------------------------------------------------------ build edges
def build_edges(dist: pd.DataFrame, sensors: pd.DataFrame, forecast_adj: np.ndarray | None = None) -> pd.DataFrame:
    """edges.csv content: one directed row per (source, target) pair of METR-LA sensors.

    Kept: rows whose both ends are METR-LA sensors and that are not self-loops (self-loops are 0 m
    and carry no routing information). Raises on duplicates and on non-finite / non-positive
    distances instead of fixing them. ``in_forecast_graph`` marks pairs that also have a non-zero
    weight in the forecasting adjacency (a flag only; the weight itself is NOT copied here).
    """
    order = {sid: k for k, sid in enumerate(sensors["sensor_id"])}
    keep = dist["from"].isin(order) & dist["to"].isin(order) & (dist["from"] != dist["to"])
    e = dist.loc[keep].rename(columns={"from": "source_sensor", "to": "target_sensor", "cost": "distance_m"}).copy()
    if e.duplicated(["source_sensor", "target_sensor"]).any():
        raise ValueError("duplicate (source, target) rows among the METR-LA sensors")
    if not np.isfinite(e["distance_m"]).all() or (e["distance_m"] <= 0).any():
        raise ValueError("non-finite or non-positive distance between two different sensors")
    e["_i"] = e["source_sensor"].map(order)
    e["_j"] = e["target_sensor"].map(order)
    e = e.sort_values(["_i", "_j"]).reset_index(drop=True)
    e["source"] = SOURCE_LABEL
    e["edge_type"] = EDGE_TYPE
    if forecast_adj is not None:
        e["in_forecast_graph"] = forecast_adj[e["_i"].to_numpy(), e["_j"].to_numpy()] > 0
    else:
        e["in_forecast_graph"] = False
    return e[["source_sensor", "target_sensor", "distance_m", "source", "edge_type", "in_forecast_graph"]]


def build_routing_digraph(edges: pd.DataFrame, sensors: pd.DataFrame, only_forecast_edges: bool = False) -> nx.DiGraph:
    """NetworkX graph for routing. Every sensor is a node (even if it has no edges). Edge attr: distance_m."""
    G = nx.DiGraph()
    for r in sensors.itertuples(index=False):
        G.add_node(int(r.sensor_id), latitude=r.latitude, longitude=r.longitude, model_index=int(r.model_index))
    e = edges[edges["in_forecast_graph"]] if only_forecast_edges else edges
    G.add_weighted_edges_from(zip(e["source_sensor"], e["target_sensor"], e["distance_m"]), weight="distance_m")
    return G


def build_forecast_digraph(adj: np.ndarray, sensor_ids: list[int]) -> nx.DiGraph:
    """The forecasting graph as NetworkX (diagonal self-loops dropped), only to inspect its structure."""
    a = np.array(adj, dtype=float)
    np.fill_diagonal(a, 0)
    G = nx.from_numpy_array(a, create_using=nx.DiGraph)
    return nx.relabel_nodes(G, dict(enumerate(sensor_ids)))


# ---------------------------------------------------------------------------------------- validate
def graph_summary(G: nx.DiGraph) -> dict:
    """Structure of a directed graph, including how many origin->destination pairs have any path."""
    n = G.number_of_nodes()
    strong = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    weak = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    reachable = sum(len(nx.descendants(G, v)) for v in G)
    return {
        "nodes": n, "edges": G.number_of_edges(),
        "self_loops": nx.number_of_selfloops(G),
        "weak_components": len(weak), "weak_sizes": [len(c) for c in weak[:5]],
        "strong_components": len(strong), "strong_sizes": [len(c) for c in strong[:5]],
        "isolated_nodes": sorted(v for v in G if G.degree(v) - (2 if G.has_edge(v, v) else 0) == 0),
        "outside_largest_strong": sorted(set(G) - strong[0]),
        "reachable_pairs": reachable, "ordered_pairs": n * (n - 1),
        "reachable_share": reachable / (n * (n - 1)) if n > 1 else float("nan"),
        "reciprocal_edges_share": sum(G.has_edge(v, u) for u, v in G.edges) / max(G.number_of_edges(), 1),
    }


def shortest_distance_shape(G: nx.DiGraph) -> dict:
    """How 'route-like' are distance-shortest paths, and are the distances a consistent metric?

    Hops are counted over all reachable ordered pairs (the hop count is sensitive to near-ties).
    Triangle test: if the distances were exact shortest-path distances, a direct edge A->B could never
    be longer than a detour A->...->B built from other edges. Rounding makes tiny violations normal,
    so only savings above TRIANGLE_TOL are counted as real.
    """
    hops, saving = [], []
    for src, (dists, paths) in nx.all_pairs_dijkstra(G, weight="distance_m"):
        for dst, p in paths.items():
            if dst == src:
                continue
            hops.append(len(p) - 1)
            if G.has_edge(src, dst):
                direct = G[src][dst]["distance_m"]
                saving.append(max(0.0, (direct - dists[dst]) / direct))
    hops, saving = np.array(hops), np.array(saving)
    return {"pairs": len(hops), "mean_hops": float(hops.mean()), "median_hops": float(np.median(hops)),
            "max_hops": int(hops.max()), "share_single_edge": float((hops == 1).mean()),
            "edges_tested": len(saving),
            "edges_beaten_over_tol": int((saving > TRIANGLE_TOL).sum()),
            "share_within_tol": float((saving <= TRIANGLE_TOL).mean()),
            "saving_median": float(np.median(saving)), "saving_max": float(saving.max())}


def derive_forecast_adjacency(edges_all: pd.DataFrame, sensors: pd.DataFrame, k: float = 0.1) -> np.ndarray:
    """Re-derive the Gaussian adjacency from the distances with DCRNN's own recipe (gen_adj_mx.py).

    Used only as a CONSISTENCY CHECK that the two graphs describe the same sensors/pairs.
    """
    order = {sid: i for i, sid in enumerate(sensors["sensor_id"])}
    D = np.full((N_SENSORS, N_SENSORS), np.inf)
    np.fill_diagonal(D, 0.0)
    D[edges_all["source_sensor"].map(order), edges_all["target_sensor"].map(order)] = edges_all["distance_m"]
    std = D[~np.isinf(D)].std()                      # includes the zero diagonal, as DCRNN's script does
    A = np.exp(-np.square(D / std))
    A[A < k] = 0
    return A


def validate(sensors: pd.DataFrame, dist: pd.DataFrame, adj_ids: list[int], adj_pkl: np.ndarray,
             adj_zip: np.ndarray | None = None) -> dict:
    """Run every check and return the facts. Raises nothing for data findings: they go in the report."""
    r: dict = {}
    sid = list(sensors["sensor_id"])
    r["n_sensors"] = len(sid)
    r["order_matches_adj_pkl"] = sid == adj_ids
    r["adj_pkl_shape"] = adj_pkl.shape
    if adj_zip is None:
        r["adj_pkl_vs_zip"] = None
    else:
        diff = float(np.abs(adj_pkl - adj_zip).max()) if adj_pkl.shape == adj_zip.shape else float("inf")
        r["adj_pkl_vs_zip"] = {"shape_equal": adj_pkl.shape == adj_zip.shape, "max_abs_diff": diff,
                               "same_nonzero_pattern": bool(adj_pkl.shape == adj_zip.shape and np.array_equal(adj_pkl > 0, adj_zip > 0)),
                               "bit_identical": bool(adj_pkl.shape == adj_zip.shape and np.array_equal(adj_pkl, adj_zip))}
    r["audit"] = audit_distance_file(dist, sensors)
    A_forecast = adj_pkl
    edges = build_edges(dist, sensors, A_forecast)
    r["edges"] = edges
    r["gaussian_rederived_equals_adj_pkl"] = bool(np.allclose(derive_forecast_adjacency(edges, sensors), adj_pkl, atol=1e-6))
    r["forecast_offdiag_nonzero"] = int(((adj_pkl > 0) & ~np.eye(len(adj_pkl), dtype=bool)).sum())
    r["forecast_diag_nonzero"] = int((np.diag(adj_pkl) > 0).sum())
    r["forecast_symmetric"] = bool(np.allclose(adj_pkl, adj_pkl.T))
    r["forecast_weight_range_nonzero"] = (float(adj_pkl[adj_pkl > 0].min()), float(adj_pkl.max()))
    r["flag_matches_forecast_nonzero"] = int(edges["in_forecast_graph"].sum()) == r["forecast_offdiag_nonzero"]
    r["max_distance_in_forecast_graph_m"] = float(edges.loc[edges["in_forecast_graph"], "distance_m"].max())
    r["min_distance_outside_forecast_graph_m"] = float(edges.loc[~edges["in_forecast_graph"], "distance_m"].min())
    G_f = build_forecast_digraph(adj_pkl, sid)
    G_dense = build_routing_digraph(edges, sensors)
    G_sparse = build_routing_digraph(edges, sensors, only_forecast_edges=True)
    r["forecast_graph"] = graph_summary(G_f)
    r["routing_dense"] = graph_summary(G_dense)
    r["routing_sparse"] = graph_summary(G_sparse)
    r["shape_dense"] = shortest_distance_shape(G_dense)
    r["shape_sparse"] = shortest_distance_shape(G_sparse)
    return r


# ------------------------------------------------------------------------------------------ report
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_report(r: dict, hashes: dict[str, str]) -> str:
    a, fg, rd, rs = r["audit"], r["forecast_graph"], r["routing_dense"], r["routing_sparse"]
    sd, ss = r["shape_dense"], r["shape_sparse"]
    yes = lambda b: "PASS" if b else "**FAIL**"
    z = r["adj_pkl_vs_zip"]
    if z is None:
        zip_line = "not checked"
    else:
        ok = z["shape_equal"] and z["same_nonzero_pattern"] and z["max_abs_diff"] < 1e-6
        zip_line = (f"{yes(ok)}: same non-zero pattern = {z['same_nonzero_pattern']}, max abs difference {z['max_abs_diff']:.1e}, "
                    f"bit-identical = {z['bit_identical']} (the two float32 files differ by rounding only)")
    hash_rows = "\n".join(f"| `{n}` | `{h}` |" for n, h in hashes.items())
    return f"""# Graph validation report (Phase 2)

Generated by `python -m src.graph_builder` (run from `smart_route_advisor/`). Numbers below are computed, not typed in.
Nothing was silently fixed: where the data has a quirk it is listed under "Findings".

## 1. Sources

| File | sha256 |
|---|---|
{hash_rows}

* Coordinates: `graph_sensor_locations.csv`, official DCRNN repo (`liyaguang/DCRNN`, `data/sensor_graph/`). Copied unchanged into `sensors.csv`.
* Routing distances: `distances_la_2012.csv`, same repo. DCRNN's README calls them "pre-calculated road network distances between sensors"; the file itself has no documentation, so units were checked (section 3).
* Forecasting graph: `adj_mx.pkl` (same repo) and `adj_mat.npy` (inside `METR-LA.zip`, used by the notebook). Read-only here.

## 2. Sensors and alignment

| Check | Result |
|---|---|
| Sensors in `sensors.csv` | {r['n_sensors']} (expected {N_SENSORS}): {yes(r['n_sensors'] == N_SENSORS)} |
| Order of `graph_sensor_locations.csv` == order of `adj_mx.pkl` ids | {yes(r['order_matches_adj_pkl'])} |
| `adj_mx.pkl` vs `adj_mat.npy` from the zip | {zip_line} |
| All {N_SENSORS} sensors appear in the distance file | {yes(not a['metr_la_sensors_missing'])} ({a['metr_la_sensors_found']} found) |

`model_index` in `sensors.csv` is the sensor's position 0..206 in the adjacency, which is the node order the models use.
**Not checked in this run:** the order of the speed columns in `metr-la.h5` (the host of that file is not reachable from the sandbox that produced this report). The notebook (cell 44) asserts `locations.sensor_id == speed.columns` and that run passed, so the chain h5 order == locations order == adjacency order rests on that assertion.

## 3. What `distances_la_2012.csv` is

* Columns `from, to, cost`; one row per ordered sensor pair. {a['rows_total']:,} rows, covering {a['sensors_in_file']:,} sensor ids, of which {a['metr_la_sensors_found']} are the METR-LA sensors.
* **Units: meters.** Evidence: for the {a['rows_within_207_nonself']:,} METR-LA pairs, `cost` divided by the straight-line GPS distance has median {a['ratio_median']:.2f} and minimum {a['ratio_min']:.2f}; only {a['ratio_lt_1']} rows are below 1.0. A road distance cannot be shorter than the straight line (the {a['ratio_lt_1']} exceptions were not investigated), and kilometres would give ratios near 0.001. The file does not say "meters"; this is an inference from the data.
* **Directed.** {a['reverse_edge_exists']:,} edges have a reverse edge, but only {a['reverse_identical']:,} of those have the same distance (median relative difference {_pct(a['reverse_median_rel_diff'])}). A->B and B->A usually differ, which a directed road network (one-way streets, ramps) would produce; the file does not say why.
* It is a **distance table, not a list of road segments**: a row means "the network distance from sensor A to sensor B is X m", up to about {a['cost_max']:,.0f} m. A sensor has {rd['edges'] / rd['nodes']:.0f} outgoing pairs on average, far more than any real road junction has.
* It matches the forecasting graph: re-running DCRNN's `gen_adj_mx.py` recipe (Gaussian kernel, std of distances, threshold 0.1) on it reproduces `adj_mx.pkl`: {yes(r['gaussian_rederived_equals_adj_pkl'])}.

Quality counts (whole file): duplicate (from,to) rows = {a['duplicate_from_to_rows']}; NaN costs = {a['nan_cost']}; self-loop rows = {a['self_loop_rows']:,} (non-zero cost: {a['self_loop_rows_nonzero_cost']}); off-diagonal rows with cost <= 0 = {a['nonpositive_cost_offdiag_all']}.

## 4. `edges.csv`

* {a['rows_total']:,} raw rows -> {len(r['edges']):,} kept. Dropped on purpose: {a['rows_dropped_other_sensors']:,} rows that involve any of the {a['sensors_in_file'] - N_SENSORS:,} sensors outside METR-LA, and the {a['self_loop_rows_in_207']} self-loops of METR-LA sensors (0 m).
* Only {len(r['edges']):,} of the {a['possible_ordered_pairs']:,} possible ordered pairs are present: pairs farther apart than about {a['cost_max']:,.0f} m are simply absent from the source file.
* Columns: `source_sensor, target_sensor, distance_m, source, edge_type, in_forecast_graph`. `distance_m` is meters, copied unchanged. `edge_type` = `{EDGE_TYPE}`. `in_forecast_graph` is True when the pair also has a non-zero weight in the forecasting adjacency ({r['flag_matches_forecast_nonzero'] and 'count matches the adjacency' or '**count differs from the adjacency**'}); the Gaussian weights themselves are not copied.

## 5. The two graphs, validated separately

| | Forecasting graph (`adj_mx.pkl`) | Routing graph, all pairs (`edges.csv`) | Routing graph, forecast pairs only |
|---|---|---|---|
| Nodes | {fg['nodes']} | {rd['nodes']} | {rs['nodes']} |
| Directed edges (no self-loops) | {fg['edges']:,} | {rd['edges']:,} | {rs['edges']:,} |
| Self-loops in the matrix | {r['forecast_diag_nonzero']} (diagonal = 1) | 0 | 0 |
| Symmetric | {r['forecast_symmetric']} | no | no |
| Weakly connected components | {fg['weak_components']} (sizes {fg['weak_sizes']}) | {rd['weak_components']} (sizes {rd['weak_sizes']}) | {rs['weak_components']} (sizes {rs['weak_sizes']}) |
| Strongly connected components | {fg['strong_components']} (largest {fg['strong_sizes'][0]}) | {rd['strong_components']} (sizes {rd['strong_sizes']}) | {rs['strong_components']} (largest {rs['strong_sizes'][0]}) |
| Sensors with no edges | {fg['isolated_nodes']} | {rd['isolated_nodes']} | {rs['isolated_nodes']} |
| Sensors outside the largest strong component | {len(fg['outside_largest_strong'])} | {rd['outside_largest_strong']} | {len(rs['outside_largest_strong'])} |
| Origin->destination pairs with a directed path | {fg['reachable_pairs']:,} of {fg['ordered_pairs']:,} ({_pct(fg['reachable_share'])}) | {rd['reachable_pairs']:,} of {rd['ordered_pairs']:,} ({_pct(rd['reachable_share'])}) | {rs['reachable_pairs']:,} of {rs['ordered_pairs']:,} ({_pct(rs['reachable_share'])}) |

Forecast-graph weights: non-zero range {r['forecast_weight_range_nonzero'][0]:.3f} to {r['forecast_weight_range_nonzero'][1]:.3f}. The longest pair kept in the forecasting graph is {r['max_distance_in_forecast_graph_m']:,.0f} m; the shortest pair left out is {r['min_distance_outside_forecast_graph_m']:,.0f} m (the Gaussian threshold acts as a distance cut-off).

### What distance-shortest paths look like on each routing graph

| | All pairs | Forecast pairs only |
|---|---|---|
| Ordered pairs with a path | {sd['pairs']:,} | {ss['pairs']:,} |
| Mean / median / max hops | {sd['mean_hops']:.2f} / {sd['median_hops']:.0f} / {sd['max_hops']} | {ss['mean_hops']:.2f} / {ss['median_hops']:.0f} / {ss['max_hops']} |
| Paths that are one single edge | {_pct(sd['share_single_edge'])} | {_pct(ss['share_single_edge'])} |
| Triangle test: edges where no detour is shorter by more than {TRIANGLE_TOL:.1%} | {sd['edges_tested'] - sd['edges_beaten_over_tol']:,} of {sd['edges_tested']:,} ({sd['share_within_tol']:.2%}) | {ss['edges_tested'] - ss['edges_beaten_over_tol']:,} of {ss['edges_tested']:,} ({ss['share_within_tol']:.2%}) |
| Largest detour saving on any edge (median over edges) | {sd['saving_max']:.2%} ({sd['saving_median']:.4%}) | {ss['saving_max']:.2%} ({ss['saving_median']:.4%}) |

## 6. Findings and limitations (for the final report)

1. **Sensor-network demonstration, not GPS navigation.** Nodes are 207 sensors; edges are distances between pairs of them. There are no streets, intersections or turn rules, and an ambulance cannot start or end anywhere except at a sensor.
2. **Edges are distance pairs, not road segments.** One edge can span up to {a['cost_max']/1000:.1f} km and skip many sensors. Distance-shortest paths still pass through several sensors (mean {sd['mean_hops']:.1f} hops on the all-pairs graph), because detours through sensors lying on the way add almost no distance; the exact hop count is sensitive to near-ties. When distances are turned into travel times, long edges can step over slow intermediate sensors, so how a speed is assigned to a long edge matters. Using only the forecast pairs (at most {r['max_distance_in_forecast_graph_m']/1000:.1f} km each, mean {ss['mean_hops']:.1f} hops) keeps every hop short but is less connected (table above). This is a routing-phase decision.
3. **The distances behave like a consistent road metric.** No detour through other sensors beats a direct distance by more than {sd['saving_max']:.2%}, and for {sd['share_within_tol']:.2%} of the edges the difference is under {TRIANGLE_TOL:.1%}. Differences this small are the size of the file's 0.1 m rounding; they do not suggest broken data.
4. **Directed connectivity is not complete.** Some origin/destination pairs have no directed path (table above); the advisor must handle "no route" explicitly.
5. **A distance travelled between two sensors passes road the sensors do not measure.** Applying one sensor's predicted speed to the whole stretch is an approximation.
6. **Units are an inference** (meters), supported by comparison with GPS distances, not by documentation.
7. **Not verified:** whether the distances come from the same road network at 2012 and whether any pair has changed since; and the `metr-la.h5` column order (see section 2).
8. **Future improvement:** for routing between arbitrary places, use a real road network (for example OpenStreetMap) and snap sensors to it. Not done here.
"""


# --------------------------------------------------------------------------------------------- main
def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name in RAW_FILES:
        ensure_raw(name)
    sensors = load_sensor_locations()
    ids, adj_pkl = load_model_adjacency()
    adj_zip = load_adjacency_from_zip()
    dist = load_road_distances()
    result = validate(sensors, dist, ids, adj_pkl, adj_zip)

    sensors.to_csv(PROCESSED_DIR / "sensors.csv", index=False)
    result["edges"].to_csv(PROCESSED_DIR / "edges.csv", index=False)
    hashes = {n: sha256_of(RAW_DIR / n) for n in RAW_FILES}
    (PROCESSED_DIR / "graph_validation_report.md").write_text(render_report(result, hashes), encoding="utf-8")

    print(f"sensors.csv: {len(sensors)} rows | edges.csv: {len(result['edges']):,} rows")
    print(f"order matches adj_mx.pkl: {result['order_matches_adj_pkl']} | "
          f"pkl vs zip adj_mat: {result['adj_pkl_vs_zip']} | "
          f"Gaussian re-derived == pkl: {result['gaussian_rederived_equals_adj_pkl']}")
    for k in ("forecast_graph", "routing_dense", "routing_sparse"):
        s = result[k]
        print(f"{k}: {s['edges']:,} edges, weak {s['weak_components']}, strong {s['strong_components']}, "
              f"reachable {s['reachable_share']:.1%}")
    print("wrote data/processed/{sensors.csv, edges.csv, graph_validation_report.md}")


if __name__ == "__main__":
    main()
