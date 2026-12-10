"""Application logic for the SIREN demo app: everything the UI needs EXCEPT the UI (no Streamlit import here).

It only glues together existing modules; it contains no model-loading, forecasting or routing algorithm of its own:
    forecasting : ``src.forecasting.predict_traffic``  (default model = MTGNN)
    routing     : ``src.route_advisor.recommend_route`` (Phase 4, Dijkstra on travel time)
    data        : ``src.data_loader`` (historical METR-LA)

SIREN is currently a sensor-network demonstration using historical METR-LA data. It is not a live traffic service
or a real GPS navigation system.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

STATEMENT = ("SIREN is currently a sensor-network demonstration using historical METR-LA data. "
             "It is not a live traffic service or real GPS navigation system.")
HORIZONS = (15, 30, 60)                                   # minutes offered in the UI (the model predicts 5 ... 60)
DEFAULT_WINDOW_END = "2012-06-18 17:00"                   # weekday evening rush hour inside the TEST split
DEFAULT_ORIGIN, DEFAULT_DESTINATION = 760650, 773916      # the Phase 4 demo pair


class AppError(Exception):
    """A problem the UI shows to the user as a readable message (never a traceback)."""


# ------------------------------------------------------------------------------------ environment
def preflight(root: Path | str = config.ROOT, model: str = config.DEFAULT_MODEL) -> list[str]:
    """Human-readable list of problems that would stop the app (empty = ready). Checks files only, no loading."""
    root, problems = Path(root), []
    need = [(root / "data" / "processed" / "sensors.csv", "sensor table", "python -m src.graph_builder"),
            (root / "data" / "processed" / "edges.csv", "sensor graph edges", "python -m src.graph_builder"),
            (root / "models" / (model if model.endswith(".pt") else f"{model}.pt"), f"trained {model} weights",
             "restore models/ from the repository (they are committed; the app never retrains)")]
    for path, what, fix in need:
        if not path.is_file():
            problems.append(f"Missing {what}: {path.relative_to(root) if path.is_relative_to(root) else path}. Fix: {fix}.")
    raw = root / "data" / "raw"
    if not ((raw / "node_values.npy").is_file() or (raw / "METR-LA.zip").is_file()):
        problems.append("Missing historical METR-LA data: data/raw/METR-LA.zip. Fix: run `python -m src.graph_builder` once "
                        "(it downloads the file); the app itself never downloads anything.")
    return problems


def missing_dependencies() -> list[str]:
    out = []
    for mod, pip in (("torch", "torch"), ("networkx", "networkx"), ("pandas", "pandas"), ("matplotlib", "matplotlib"),
                     ("streamlit", "streamlit")):
        try:
            __import__(mod)
        except ImportError:
            out.append(pip)
    return out


# --------------------------------------------------------------------------------------- data
def load_sensors() -> pd.DataFrame:
    from .route_advisor import load_sensors as _load
    try:
        s = _load()
    except FileNotFoundError as e:
        raise AppError(f"Sensor table not found ({e.filename}). Run `python -m src.graph_builder`.") from e
    if len(s) != config.N_SENSORS or sorted(s["model_index"]) != list(range(config.N_SENSORS)):
        raise AppError(f"sensors.csv must list {config.N_SENSORS} sensors with model_index 0..{config.N_SENSORS - 1}.")
    return s


def load_history() -> tuple[np.ndarray, pd.DatetimeIndex]:
    """(data (T, 207, 2), 5-minute timestamps) of the historical METR-LA recording."""
    from . import data_loader as dl
    problems = [p for p in preflight() if "METR-LA" in p]
    if problems:
        raise AppError(problems[0])
    try:
        data = dl.load_metr_la()
    except (OSError, ValueError, KeyError) as e:
        raise AppError(f"Could not read the historical METR-LA data: {e}") from e
    return data, dl.metr_la_timestamps(len(data))


def history_bounds(stamps: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last supported WINDOW END time (a window needs 11 earlier steps)."""
    return stamps[config.SEQ_IN - 1], stamps[-1]


def locate_window_end(stamps: pd.DatetimeIndex, when) -> int:
    """Row index of a window end time. Raises AppError for unparsable, off-grid or out-of-range times."""
    try:
        ts = pd.Timestamp(when)
    except (ValueError, TypeError) as e:
        raise AppError(f"Invalid timestamp {when!r}: {e}") from e
    if pd.isna(ts):
        raise AppError(f"Invalid timestamp {when!r}.")
    lo, hi = history_bounds(stamps)
    if ts < lo or ts > hi:
        raise AppError(f"{ts} is outside the recorded history: supported window end times are {lo} to {hi}.")
    if ts not in stamps:
        raise AppError(f"{ts} is not on the 5-minute grid of the recording (use minutes that are multiples of 5).")
    return int(stamps.get_loc(ts))


def split_of(t: int, num_steps: int) -> str:
    """'train', 'validation' or 'test': the Phase 3 split the window (ending at row t) belongs to."""
    from . import data_loader as dl
    st = dl.split_starts(num_steps)
    for name, label in (("train", "train"), ("val", "validation"), ("test", "test")):
        if int(st[name][0]) <= t <= int(st[name][-1]):
            return label
    return "outside the evaluated splits (last 12 steps)"


def get_window(data: np.ndarray, t: int) -> np.ndarray:
    """(12, 207) speeds in mph of the 12 steps ending at row t; 0 = missing reading."""
    if t < config.SEQ_IN - 1 or t >= len(data):
        raise AppError(f"row {t} cannot end a {config.SEQ_IN}-step window.")
    return np.array(data[t - config.SEQ_IN + 1:t + 1, :, 0], dtype=float)


# ------------------------------------------------------------------------------------ forecasting
class ForecastCache:
    """Full (12, 207) forecasts, keyed by (model, window end time, hash of the window values).

    The key contains the window CONTENT, so a different window can never be answered with an old forecast. The horizon is
    not part of the key: one inference gives all 12 horizons, so changing the horizon, origin, destination or graph never
    triggers inference again. ``calls`` counts real ``predict_traffic`` calls (used by the tests).
    """

    def __init__(self, max_items: int = 64):
        self.max_items, self._store, self.calls = max_items, {}, 0

    @staticmethod
    def key(window: np.ndarray, last_timestamp, model) -> tuple:
        w = np.ascontiguousarray(window, dtype=np.float64)
        return (str(model or config.DEFAULT_MODEL), str(pd.Timestamp(last_timestamp)), hashlib.sha1(w.tobytes()).hexdigest())

    def get(self, window: np.ndarray, last_timestamp, model=None, predictor=None) -> np.ndarray:
        k = self.key(window, last_timestamp, model)
        if k not in self._store:
            if predictor is None:
                from .forecasting import predict_traffic as predictor
            self.calls += 1
            try:
                f = np.asarray(predictor(window, last_timestamp, model=model), dtype=float)
            except FileNotFoundError as e:
                raise AppError(f"Model weights not found: {e.filename or e}. The app does not retrain; restore models/.") from e
            except (RuntimeError, KeyError, ValueError, OSError, EOFError) as e:
                raise AppError(f"The forecasting model could not be loaded or run: {type(e).__name__}: {e}") from e
            if f.shape != (config.SEQ_OUT, config.N_SENSORS):
                raise AppError(f"Forecast has shape {f.shape}, expected {(config.SEQ_OUT, config.N_SENSORS)}.")
            if len(self._store) >= self.max_items:
                self._store.pop(next(iter(self._store)))
            self._store[k] = f
        return self._store[k]


def forecast_at(full_forecast: np.ndarray, horizon_minutes: int) -> np.ndarray:
    from .forecasting import speeds_at_horizon
    return speeds_at_horizon(full_forecast, horizon_minutes)


def predicted_speed_table(full_forecast: np.ndarray, horizon_minutes: int, sensors: pd.DataFrame) -> pd.DataFrame:
    """One row per sensor: predicted speed at the horizon and whether the route advisor can use it."""
    from .route_advisor import classify_speed
    v = forecast_at(full_forecast, horizon_minutes)
    t = sensors.sort_values("model_index").copy()
    t["predicted_mph"] = v[t["model_index"].to_numpy()]
    t["usable"] = [classify_speed(x) is None for x in t["predicted_mph"]]
    t["problem"] = [classify_speed(x) or "" for x in t["predicted_mph"]]
    return t[["sensor_id", "latitude", "longitude", "predicted_mph", "usable", "problem"]].reset_index(drop=True)


# --------------------------------------------------------------------------------------- routing
def recommend(origin: int, destination: int, window: np.ndarray, last_timestamp, horizon_minutes: int,
              graph: str, full_forecast: np.ndarray) -> dict:
    """Phase 4 ``recommend_route`` with the already-computed MTGNN forecast supplied through its ``forecaster`` hook,
    so no second inference happens. The routing itself is entirely Phase 4's."""
    from .route_advisor import RouteAdvisorError, recommend_route
    sensors = set(load_sensors()["sensor_id"].astype(int))
    for role, s in (("origin", origin), ("destination", destination)):
        if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or int(s) not in sensors:
            raise AppError(f"{role} sensor {s!r} is not one of the {len(sensors)} sensors in sensors.csv.")
    try:
        return recommend_route(int(origin), int(destination), window, last_timestamp, horizon_minutes, graph=graph,
                               forecaster=lambda w, t, h: forecast_at(full_forecast, h))
    except (RouteAdvisorError, ValueError) as e:
        raise AppError(str(e)) from e


def time_comparison(result: dict) -> dict:
    """The two comparison types, kept apart. Missing values are None (never filled in).

    own_speed_source : baseline route with baseline speeds vs MTGNN route with MTGNN speeds (different information)
    same_forecast    : BOTH routes with the same MTGNN forecast speeds (the fairer comparison of the two routes)
    """
    c, b, m = result["comparison"], result["baseline"], result["mtgnn"]
    ok = b.get("status") == "ok" and m.get("status") == "ok"
    own = {"baseline_min": b.get("estimated_time_min") if ok else None, "mtgnn_min": m.get("estimated_time_min") if ok else None,
           "difference_min": c["time_difference_min"], "baseline_distance_m": b.get("distance_m") if ok else None,
           "mtgnn_distance_m": m.get("distance_m") if ok else None}
    bu, mu = c["baseline_route_under_mtgnn_speeds"], c["mtgnn_route_under_mtgnn_speeds"]
    same = {"baseline_route_min": bu["estimated_time_min"] if bu else None,
            "mtgnn_route_min": mu["estimated_time_min"] if mu else None,
            "time_saved_by_mtgnn_route_min": c["time_saved_min_under_mtgnn_speeds"]}
    return {"route_changed": c["route_changed"], "own_speed_source": own, "same_forecast": same}


def look_back(result: dict, data: np.ndarray, t: int, horizon_minutes: int) -> dict | None:
    """Optional check with the speeds that were really RECORDED ``horizon`` minutes after the window (history only; a real
    router would not have them). None when the recording has no such row, or either route needs an unusable speed."""
    from .demo_route import realized_minutes
    from .route_advisor import build_graph
    row = t + config.minutes_to_step(horizon_minutes)
    if row >= len(data) or result["comparison"]["route_changed"] is None:
        return None
    G, actual = build_graph(result["graph"]), np.asarray(data[row, :, 0], dtype=float)
    b, m = (realized_minutes(G, result[k]["route"], actual) for k in ("baseline", "mtgnn"))
    if b is None or m is None:
        return None
    return {"recorded_at": str(pd.Timestamp(result["last_timestamp"]) + pd.Timedelta(minutes=horizon_minutes)),
            "baseline_route_min": b, "mtgnn_route_min": m}
