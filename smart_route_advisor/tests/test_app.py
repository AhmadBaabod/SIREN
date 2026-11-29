"""Phase 5 tests: application logic (src/app_logic.py), figures (src/app_plots.py) and the Streamlit app (app.py).

The expensive step (MTGNN inference) is mocked wherever the test is about the UI or the cache; a few tests use the real
model on one window to prove the integration. Run from smart_route_advisor/:   python -m pytest tests/test_app.py -v
"""
import datetime as dt
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import app_logic as al, app_plots as ap, config, route_advisor as ra  # noqa: E402

N = config.N_SENSORS
ROOT = config.ROOT
APP = str(ROOT / "app.py")
needs_data = pytest.mark.skipif(not ((config.RAW_DIR / "METR-LA.zip").is_file() or (config.RAW_DIR / "node_values.npy").is_file()),
                                reason="METR-LA data missing (python -m src.graph_builder)")
pytestmark = needs_data


@pytest.fixture(scope="module")
def history():
    return al.load_history()


@pytest.fixture(scope="module")
def sensors():
    return al.load_sensors()


@pytest.fixture(scope="module")
def real_forecast(history):
    """One REAL MTGNN forecast for the default window (used by the integration tests)."""
    data, stamps = history
    t = al.locate_window_end(stamps, al.DEFAULT_WINDOW_END)
    w = al.get_window(data, t)
    return t, w, al.ForecastCache().get(w, stamps[t])


def fake_predictor(window, last_timestamp, model=None):
    """Cheap stand-in for predict_traffic: depends on the window content, so different windows give different forecasts."""
    base = 30 + 20 * np.tanh(window.mean() / 50)
    return np.clip(base + np.sin(np.arange(N) / 7.0)[None, :] * 8 + np.arange(1, 13)[:, None] * 0.3, 5, 90)


# ------------------------------------------------------------------------------- import and config
def test_app_modules_import_and_use_the_project_configuration():
    assert config.DEFAULT_MODEL == "mtgnn" and config.N_SENSORS == 207
    assert al.HORIZONS == (15, 30, 60)
    assert all(h in config.REPORT_MINUTES for h in al.HORIZONS)
    assert al.STATEMENT.startswith("SIREN is currently a sensor-network demonstration using historical METR-LA data.")
    assert "not a live traffic service or real GPS navigation system" in al.STATEMENT


def test_environment_checks_pass_on_the_restored_project():
    assert al.preflight() == [] and al.missing_dependencies() == []


def test_preflight_names_each_missing_file(tmp_path):
    msgs = al.preflight(tmp_path)
    text = "\n".join(msgs)
    assert len(msgs) == 4
    assert "sensors.csv" in text and "edges.csv" in text and "mtgnn weights" in text and "METR-LA" in text
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "mtgnn.pt").write_bytes(b"x")
    assert "weights" not in "\n".join(al.preflight(tmp_path))


# ---------------------------------------------------------------------------- sensors, historical window
def test_sensor_table_is_valid(sensors):
    assert len(sensors) == N and sensors["sensor_id"].is_unique
    assert al.DEFAULT_ORIGIN in set(sensors["sensor_id"]) and al.DEFAULT_DESTINATION in set(sensors["sensor_id"])


def test_sensor_table_with_wrong_content_is_refused(monkeypatch, sensors):
    monkeypatch.setattr(ra, "load_sensors", lambda *a, **k: sensors.iloc[:10])
    with pytest.raises(al.AppError, match="207"):
        al.load_sensors()


def test_window_end_validation(history):
    data, stamps = history
    lo, hi = al.history_bounds(stamps)
    assert str(lo) == "2012-03-01 00:55:00" and hi == stamps[-1]
    assert al.locate_window_end(stamps, "2012-06-18 17:00") == int(stamps.get_loc(pd.Timestamp("2012-06-18 17:00")))
    assert al.locate_window_end(stamps, lo) == 11 and al.locate_window_end(stamps, hi) == len(stamps) - 1
    for bad, why in [("2012-03-01 00:50", "outside"), ("2012-06-28 00:00", "outside"), ("2011-01-01", "outside"),
                     ("2012-06-18 17:02", "5-minute grid"), ("not a date", "Invalid"), (None, "Invalid"), ("", "Invalid"),
                     (pd.NaT, "Invalid")]:
        with pytest.raises(al.AppError, match=why):
            al.locate_window_end(stamps, bad)


def test_window_has_the_right_rows_and_shape(history):
    data, stamps = history
    t = al.locate_window_end(stamps, "2012-06-18 17:00")
    w = al.get_window(data, t)
    assert w.shape == (12, N) and w.dtype == np.float64
    assert np.array_equal(w, data[t - 11:t + 1, :, 0])
    assert (stamps[t - 11], stamps[t]) == (pd.Timestamp("2012-06-18 16:05"), pd.Timestamp("2012-06-18 17:00"))
    for bad in (3, 10, len(data), -1):
        with pytest.raises(al.AppError):
            al.get_window(data, bad)


def test_split_labels(history):
    data, stamps = history
    n = len(data)
    f = lambda s: al.split_of(al.locate_window_end(stamps, s), n)  # noqa: E731
    assert f("2012-03-01 00:55") == "train" and f("2012-05-23 06:40") == "train"
    assert f("2012-05-23 06:45") == "validation" and f("2012-06-04 04:05") == "validation"
    assert f("2012-06-04 04:10") == "test" and f(al.DEFAULT_WINDOW_END) == "test" and f("2012-06-27 22:55") == "test"
    assert "outside" in f("2012-06-27 23:55")


def test_missing_history_file_gives_a_readable_error(monkeypatch):
    monkeypatch.setattr(al, "preflight", lambda *a, **k: ["Missing historical METR-LA data: data/raw/METR-LA.zip. Fix: run it."])
    with pytest.raises(al.AppError, match="Missing historical METR-LA data"):
        al.load_history()


# ------------------------------------------------------------------------- forecasting integration + cache
def test_forecast_cache_runs_inference_once_per_window_and_never_returns_a_stale_forecast(history):
    data, stamps = history
    calls = []

    def pred(w, ts, model=None):
        calls.append((str(ts), float(w.sum())))
        return fake_predictor(w, ts, model)

    cache = al.ForecastCache()
    t = al.locate_window_end(stamps, "2012-06-18 17:00")
    w = al.get_window(data, t)
    a = cache.get(w, stamps[t], predictor=pred)
    b = cache.get(w.copy(), stamps[t], predictor=pred)                      # same content, new array object: hit
    assert cache.calls == 1 and np.array_equal(a, b) and a.shape == (12, N)
    c = cache.get(al.get_window(data, t + 1), stamps[t + 1], predictor=pred)  # next 5-minute window: new inference
    assert cache.calls == 2 and not np.array_equal(a, c)
    cache.get(w, stamps[t] + pd.Timedelta(minutes=5), predictor=pred)       # same values, other time of day: new inference
    assert cache.calls == 3
    w2 = w.copy(); w2[0, 0] += 1.0                                          # same time, one different value: new inference
    cache.get(w2, stamps[t], predictor=pred)
    assert cache.calls == 4
    cache.get(w, stamps[t], model="lstm", predictor=pred)                   # other model: new inference
    assert cache.calls == 5
    cache.get(w, stamps[t], predictor=pred)                                 # the first one is still cached
    assert cache.calls == 5 and len(calls) == 5


def test_forecast_cache_evicts_the_oldest_entry(history):
    data, stamps = history
    cache = al.ForecastCache(max_items=2)
    ts = [al.locate_window_end(stamps, f"2012-06-18 17:{m:02d}") for m in (0, 5, 10)]
    for t in ts:
        cache.get(al.get_window(data, t), stamps[t], predictor=fake_predictor)
    assert len(cache._store) == 2 and cache.calls == 3
    cache.get(al.get_window(data, ts[0]), stamps[ts[0]], predictor=fake_predictor)     # evicted -> recomputed
    assert cache.calls == 4


def test_horizon_change_does_not_need_new_inference(real_forecast, sensors):
    t, w, f = real_forecast
    a, b, c = (al.forecast_at(f, h) for h in al.HORIZONS)
    assert a.shape == b.shape == c.shape == (N,)
    assert np.array_equal(a, f[2]) and np.array_equal(b, f[5]) and np.array_equal(c, f[11])
    assert not np.array_equal(a, c)


def test_real_forecast_equals_calling_predict_traffic_directly(history, real_forecast):
    from src.forecasting import predict_traffic
    data, stamps = history
    t, w, f = real_forecast
    assert f.shape == (12, N) and np.isfinite(f).all()
    assert np.array_equal(f, predict_traffic(w, stamps[t]))                 # same seed, same model, bit-identical


def test_predictor_failures_become_readable_errors(history):
    data, stamps = history
    w = al.get_window(data, 100)

    def boom(exc):
        def p(*a, **k):
            raise exc
        return p
    for exc, text in [(FileNotFoundError(2, "No such file", "models/mtgnn.pt"), "Model weights not found"),
                      (RuntimeError("size mismatch for head.weight"), "could not be loaded or run"),
                      (KeyError("missing key"), "could not be loaded or run"),
                      (EOFError("truncated"), "could not be loaded or run")]:
        with pytest.raises(al.AppError, match=text):
            al.ForecastCache().get(w, stamps[100], predictor=boom(exc))
    with pytest.raises(al.AppError, match="shape"):
        al.ForecastCache().get(w, stamps[100], predictor=lambda *a, **k: np.zeros((5, N)))


def test_failed_inference_is_not_cached(history):
    data, stamps = history
    w, state = al.get_window(data, 100), {"fail": True}

    def flaky(*a, **k):
        if state["fail"]:
            raise RuntimeError("boom")
        return fake_predictor(w, None)
    cache = al.ForecastCache()
    with pytest.raises(al.AppError):
        cache.get(w, stamps[100], predictor=flaky)
    state["fail"] = False
    assert cache.get(w, stamps[100], predictor=flaky).shape == (12, N)


def test_missing_weights_file_is_reported_by_the_real_loader(history, monkeypatch, tmp_path):
    from src import forecasting
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)                    # an empty models folder
    from src import models
    monkeypatch.setattr(models, "MODELS_DIR", tmp_path, raising=False)
    forecasting._CACHE.clear()
    data, stamps = history
    try:
        with pytest.raises(al.AppError):
            al.ForecastCache().get(al.get_window(data, 100), stamps[100], model="lstm")
    finally:
        forecasting._CACHE.clear()


def test_predicted_speed_table_flags_unusable_values(sensors):
    f = np.full((12, N), 45.0)
    f[2, 3], f[2, 4], f[2, 5], f[2, 6] = 0.0, -2.0, np.nan, 300.0
    t = al.predicted_speed_table(f, 15, sensors)
    assert len(t) == N and list(t["sensor_id"]) == list(sensors.sort_values("model_index")["sensor_id"])
    assert (~t["usable"]).sum() == 4 and t.loc[~t["usable"], "problem"].str.len().gt(0).all()
    assert t.loc[3, "predicted_mph"] == 0.0 and not t.loc[3, "usable"]
    assert al.predicted_speed_table(f, 30, sensors)["usable"].all()          # another horizon row is clean


# -------------------------------------------------------------------------------- routing integration
def test_recommend_uses_the_supplied_forecast_for_the_selected_horizon(history, real_forecast, monkeypatch):
    data, stamps = history
    t, w, f = real_forecast
    seen = {}
    real = ra.recommend_route

    def spy(o, d, window, ts, h, **kw):
        seen["forecast"] = kw["forecaster"](window, ts, h)
        seen["h"], seen["graph"] = h, kw["graph"]
        return real(o, d, window, ts, h, **kw)
    monkeypatch.setattr(ra, "recommend_route", spy)
    r = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[t], 30, "forecast", f)
    assert seen["h"] == 30 and seen["graph"] == "forecast" and np.array_equal(seen["forecast"], f[5])
    assert r["status"] == "ok" and r["horizon_minutes"] == 30 and r["forecast_model"] == "custom forecaster"


def test_recommend_reproduces_the_phase4_demo_route(history, real_forecast):
    data, stamps = history
    t, w, f = real_forecast
    r = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[t], 15, "forecast", f)
    assert r["mtgnn"]["route"] == [760650, 772669, 716953, 716956, 759602, 761599, 717576, 718204, 773916]
    assert r["baseline"]["hops"] == 10 and r["comparison"]["route_changed"] is True
    assert r["baseline"]["estimated_time_min"] == pytest.approx(14.16, abs=0.01)
    assert r["mtgnn"]["estimated_time_min"] == pytest.approx(15.07, abs=0.01)
    assert r["comparison"]["baseline_route_under_mtgnn_speeds"]["estimated_time_min"] == pytest.approx(15.17, abs=0.01)


def test_invalid_sensor_ids_and_bad_inputs_are_app_errors(real_forecast, history):
    data, stamps = history
    t, w, f = real_forecast
    for o, d in [(1, al.DEFAULT_DESTINATION), (al.DEFAULT_ORIGIN, 2), (None, 5), ("760650", 773916)]:
        with pytest.raises(al.AppError, match="sensor"):
            al.recommend(o, d, w, stamps[t], 15, "forecast", f)
    with pytest.raises(al.AppError):
        al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[t], 7, "forecast", f)         # bad horizon
    with pytest.raises(al.AppError):
        al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[t], 15, "osm", f)            # bad graph
    with pytest.raises(al.AppError):
        al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w[:5], stamps[t], 15, "forecast", f)   # bad window


def test_no_route_on_the_forecast_graph_is_explained(history, real_forecast):
    data, stamps = history
    t, w, f = real_forecast
    G = ra.build_graph("forecast")
    src = sorted(G)[0]
    reach = nx.descendants(G, src)
    dst = next(s for s in sorted(G) if s != src and s not in reach)
    r = al.recommend(src, dst, w, stamps[t], 15, "forecast", f)
    assert r["status"] == "no_route" and "no directed path" in r["mtgnn"]["reason"]
    cmp = al.time_comparison(r)
    assert cmp["route_changed"] is None and cmp["own_speed_source"]["mtgnn_min"] is None
    assert cmp["same_forecast"]["baseline_route_min"] is None
    json.dumps(r), json.dumps(cmp)


# ------------------------------------------------------------- the two comparison types use the right speeds
def test_comparison_types_use_the_correct_speed_sources(history):
    data, stamps = history
    w = np.full((12, N), 50.0)                                              # observed: free flow everywhere
    f = np.full((12, N), 50.0)
    G = ra.build_graph("forecast")
    r0 = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[11], 15, "forecast", f)
    mid = r0["mtgnn"]["route"][3]                                           # a sensor on the free-flow route
    mid_i = G.nodes[mid]["model_index"]
    f2 = f.copy(); f2[:, mid_i] = 4.0                                       # MTGNN predicts a jam there; nothing observed
    r = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[11], 15, "forecast", f2)
    cmp = al.time_comparison(r)
    assert cmp["route_changed"] is True and mid not in r["mtgnn"]["route"] and mid in r["baseline"]["route"]
    own, same = cmp["own_speed_source"], cmp["same_forecast"]
    # (1) own speed sources: the baseline route is timed with OBSERVED speeds (50 mph everywhere) = its free-flow time ...
    assert own["baseline_min"] == pytest.approx(r0["baseline"]["estimated_time_min"])
    assert own["baseline_min"] == pytest.approx(r["baseline"]["distance_m"] / (50 * ra.MPH_TO_MPS) / 60)
    # ... and the MTGNN route with PREDICTED speeds
    assert own["mtgnn_min"] == pytest.approx(r["mtgnn"]["estimated_time_min"])
    assert own["difference_min"] == pytest.approx(own["mtgnn_min"] - own["baseline_min"])
    # (2) same forecast: the baseline route is re-timed with the PREDICTED speeds, so the jam shows up in it
    assert same["baseline_route_min"] > own["baseline_min"] + 1
    assert same["mtgnn_route_min"] == pytest.approx(own["mtgnn_min"])
    assert same["time_saved_by_mtgnn_route_min"] == pytest.approx(same["baseline_route_min"] - same["mtgnn_route_min"])
    assert same["time_saved_by_mtgnn_route_min"] > 0
    # the baseline never sees the forecast: identical observed window -> identical baseline whatever the forecast says
    assert r["baseline"]["route"] == r0["baseline"]["route"]


def test_no_change_when_forecast_equals_observation(history):
    data, stamps = history
    w, f = np.full((12, N), 45.0), np.full((12, N), 45.0)
    r = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[11], 15, "forecast", f)
    cmp = al.time_comparison(r)
    assert cmp["route_changed"] is False
    assert cmp["own_speed_source"]["difference_min"] == pytest.approx(0.0)
    assert cmp["same_forecast"]["time_saved_by_mtgnn_route_min"] == pytest.approx(0.0)


def test_invalid_predicted_speeds_are_excluded_not_replaced(history):
    data, stamps = history
    w, f = np.full((12, N), 45.0), np.full((12, N), 45.0)
    base = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[11], 15, "forecast", f)
    victim = base["mtgnn"]["route"][2]
    f[2, ra.build_graph("forecast").nodes[victim]["model_index"]] = -3.0
    r = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[11], 15, "forecast", f)
    assert [s["sensor_id"] for s in r["mtgnn"]["invalid_sensors"]] == [victim] and r["mtgnn"]["excluded_edges"] > 0
    assert r["mtgnn"]["status"] != "ok" or victim not in r["mtgnn"]["route"]
    assert r["baseline"]["invalid_sensors"] == []


def test_look_back_uses_recorded_speeds_and_handles_the_end_of_the_recording(history, real_forecast):
    data, stamps = history
    t, w, f = real_forecast
    r = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[t], 15, "forecast", f)
    lb = al.look_back(r, data, t, 15)
    if lb is not None:
        assert lb["recorded_at"] == "2012-06-18 17:15:00" and lb["baseline_route_min"] > 0 and lb["mtgnn_route_min"] > 0
    last = len(data) - 1
    r_end = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, al.get_window(data, last), stamps[last], 15, "forecast", f)
    assert al.look_back(r_end, data, last, 15) is None                     # nothing recorded after the last row


# ------------------------------------------------------------------------------------------- figures
def test_figures_are_made_and_the_map_draws_markers_only(history, real_forecast, sensors):
    import matplotlib.figure
    data, stamps = history
    t, w, f = real_forecast
    r = al.recommend(al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION, w, stamps[t], 15, "forecast", f)
    figs = [ap.forecast_figure(w, f, sensors, [al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION], 15),
            ap.time_figure(al.time_comparison(r)), ap.map_figure(r, sensors, "forecast")]
    assert all(isinstance(x, matplotlib.figure.Figure) for x in figs)
    ax = figs[2].axes[0]
    assert len(ax.lines) == 0 and "not a road map" in ax.get_title()      # no line segments that could pass for roads
    assert "Sensor locations only" in ax.get_title()
    import matplotlib.pyplot as plt
    plt.close("all")


def test_figures_survive_a_no_route_result(history, real_forecast, sensors):
    data, stamps = history
    t, w, f = real_forecast
    G = ra.build_graph("forecast")
    src = sorted(G)[0]
    dst = next(s for s in sorted(G) if s != src and s not in nx.descendants(G, src))
    r = al.recommend(src, dst, w, stamps[t], 15, "forecast", f)
    ap.map_figure(r, sensors, "forecast")
    ap.time_figure(al.time_comparison(r))
    import matplotlib.pyplot as plt
    plt.close("all")


# ---------------------------------------------------------------------------------- Streamlit app
@pytest.fixture
def app(monkeypatch):
    """A fresh AppTest with MTGNN inference mocked (counted); cached resources cleared between tests."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from src import forecasting
    st.cache_resource.clear()
    calls = []
    monkeypatch.setattr(forecasting, "predict_traffic",
                        lambda w, ts, horizon_minutes=None, model=None, **k: calls.append(str(ts)) or fake_predictor(w, ts, model))
    at = AppTest.from_file(APP, default_timeout=180)
    at.calls = calls
    yield at.run()
    st.cache_resource.clear()


def texts(elements):
    return " | ".join(str(e.value) for e in elements)


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_app_launches_and_states_the_limitations(app):
    assert not app.exception and not app.error
    assert al.STATEMENT in texts(app.warning)
    assert [s.value[:2] for s in app.subheader] == ["1.", "2.", "3.", "4.", "5."]
    assert metric(app, "Window ends (historical)") == "2012-06-18 17:00:00"
    assert metric(app, "Horizon") == "+15 min"
    assert "live" not in texts(app.metric).lower()


def test_sidebar_offers_only_valid_sensor_ids_horizons_and_graphs(app, sensors):
    ids = sorted(int(s) for s in sensors["sensor_id"])
    o, d = app.sidebar.selectbox[0], app.sidebar.selectbox[1]
    assert [int(x) for x in o.options] == ids and [int(x) for x in d.options] == ids
    assert (o.value, d.value) == (al.DEFAULT_ORIGIN, al.DEFAULT_DESTINATION)
    assert [int(x) for x in app.sidebar.radio[0].options] == [15, 30, 60]
    assert len(app.sidebar.radio[1].options) == 2
    with pytest.raises(Exception):
        o.set_value(12345).run()                                           # not an option -> rejected by the widget


def test_app_shows_the_route_and_both_comparison_types(app):
    assert any("Recommended sensor path" in str(m.value) for m in app.markdown)
    assert metric(app, "Hops") and "km" in metric(app, "Total distance")
    md = texts(app.markdown)
    assert "Each route with its own speed source" in md and "Both routes under the same MTGNN forecast" in md
    assert "Route changed" in md and "Baseline path" in texts(app.markdown)
    assert "always" in texts(app.caption) and "does not show that MTGNN always improves" in texts(app.caption)


def test_changing_origin_destination_horizon_or_graph_never_reruns_inference(app):
    assert len(app.calls) == 1
    app.sidebar.selectbox[0].select(716956).run()
    app.sidebar.radio[0].set_value(60).run()
    app.sidebar.radio[0].set_value(30).run()
    app.sidebar.radio[1].set_value(app.sidebar.radio[1].options[1]).run()
    app.sidebar.selectbox[1].select(718204).run()
    assert not app.exception and len(app.calls) == 1
    assert metric(app, "Horizon") == "+30 min"


def test_changing_the_window_runs_inference_once_and_returning_reuses_the_cache(app):
    app.sidebar.time_input[0].set_value(dt.time(8, 0)).run()
    assert len(app.calls) == 2 and metric(app, "Window ends (historical)") == "2012-06-18 08:00:00"
    app.sidebar.time_input[0].set_value(dt.time(17, 0)).run()
    assert len(app.calls) == 2                                              # 17:00 is cached, not recomputed
    app.sidebar.date_input[0].set_value(dt.date(2012, 6, 19)).run()
    assert len(app.calls) == 3 and metric(app, "Window ends (historical)") == "2012-06-19 17:00:00"


def test_off_grid_and_out_of_range_times_show_an_error_instead_of_crashing(app):
    app.sidebar.time_input[0].set_value(dt.time(17, 2)).run()
    assert not app.exception and "5-minute grid" in texts(app.error)
    app.sidebar.time_input[0].set_value(dt.time(0, 0)).run()
    app.sidebar.date_input[0].set_value(dt.date(2012, 3, 1)).run()          # 2012-03-01 00:00 needs 11 earlier steps
    assert not app.exception and "outside the recorded history" in texts(app.error)


def test_training_window_is_flagged_as_in_sample(app):
    app.sidebar.date_input[0].set_value(dt.date(2012, 4, 10)).run()
    assert metric(app, "Phase 3 split") == "train" and "TRAINING" in texts(app.info)


def test_same_origin_and_destination_asks_for_two_sensors(app):
    app.sidebar.selectbox[1].select(al.DEFAULT_ORIGIN).run()
    assert not app.exception and "same sensor" in texts(app.warning)
    assert "Recommended" not in texts(app.markdown)


def test_no_route_is_explained_in_the_ui(app):
    G = ra.build_graph("forecast")
    src = sorted(G)[0]
    dst = next(s for s in sorted(G) if s != src and s not in nx.descendants(G, src))
    app.sidebar.selectbox[0].select(src).run()
    app.sidebar.selectbox[1].select(dst).run()
    assert not app.exception
    assert "No MTGNN route is available" in texts(app.error) and "no directed path" in texts(app.error)
    assert "All-pairs graph" in texts(app.info)


def test_unusable_predicted_speeds_are_shown_not_hidden(monkeypatch, app):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from src import forecasting

    def bad_forecast(w, ts, horizon_minutes=None, model=None, **k):
        f = fake_predictor(w, ts)
        f[2, :5] = [0.0, -1.0, np.nan, 0.2, 500.0]                          # +15 min row
        return f
    monkeypatch.setattr(forecasting, "predict_traffic", bad_forecast)
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert metric(at, "Sensors with an unusable predicted speed") == "5"
    assert "cannot be used for routing" in texts(at.warning)


def test_missing_weights_and_model_failures_show_errors(monkeypatch, app):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from src import forecasting
    for exc, text in [(FileNotFoundError(2, "No such file", "models/mtgnn.pt"), "Model weights not found"),
                      (RuntimeError("size mismatch"), "could not be loaded or run")]:
        def boom(*a, _e=exc, **k):
            raise _e
        monkeypatch.setattr(forecasting, "predict_traffic", boom)
        st.cache_resource.clear()
        at = AppTest.from_file(APP, default_timeout=180).run()
        assert not at.exception and text in texts(at.error)
        assert not at.metric or "Hops" not in [m.label for m in at.metric]  # nothing is invented after the failure


def test_failed_preflight_stops_with_a_clear_message(monkeypatch, app):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(al, "preflight", lambda *a, **k: ["Missing trained mtgnn weights: models/mtgnn.pt. Fix: restore."])
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception and "cannot start" in texts(at.error) and "models/mtgnn.pt" in texts(at.error)
    assert al.STATEMENT in texts(at.warning)                                # the disclaimer is shown even then


def test_missing_dependency_message(monkeypatch, app):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(al, "missing_dependencies", lambda: ["networkx"])
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception and "Missing dependencies: networkx" in texts(at.error) and "pip install networkx" in texts(at.error)


def test_app_default_model_is_mtgnn_and_inference_goes_through_the_cache(app):
    assert config.DEFAULT_MODEL == "mtgnn"
    assert "MTGNN" in texts(app.sidebar.markdown)                           # the sidebar names the model that is used
    src = Path(APP).read_text()
    assert "predict_traffic(" not in src and "fc_cache.get(window, last_ts, model=None)" in src   # UI never calls the model itself
    assert len(app.calls) == 1                                              # and the cache called it exactly once


def test_ui_file_contains_no_second_routing_or_model_code():
    src = Path(APP).read_text() + Path(ROOT / "src" / "app_logic.py").read_text()
    for forbidden in ("dijkstra", "shortest_path", "load_state_dict", "torch.load", "nn.Module"):
        assert forbidden not in src
