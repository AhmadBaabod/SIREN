"""Tests for Phase 3: config, scaler, split, masked metrics, model loading, inference and model selection.

Run from smart_route_advisor/:   python -m pytest tests/test_forecasting.py -v

Almost everything uses small synthetic tensors. Two groups need more:
  * the committed weights ``models/*.pt`` (loaded for real, no data needed);
  * the real METR-LA data in data/raw/ (skipped, with a reason, when it is not downloaded).
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, data_loader as dl, evaluation as ev, forecasting as fc, models as md  # noqa: E402

ROOT = config.ROOT
EXPECTED_PARAMS = {"lstm": 51468, "tgcn": 13644, "tgcn_v2": 373313, "mtgnn": 402284}   # printed by the notebook
needs_data = pytest.mark.skipif(
    not ((config.RAW_DIR / "METR-LA.zip").is_file() or (config.RAW_DIR / "node_values.npy").is_file()),
    reason="METR-LA data missing: run `python -m src.graph_builder` once to download it")


# ------------------------------------------------------------------------------- horizon indexing
@pytest.mark.parametrize("minutes,index", [(5, 0), (15, 2), (30, 5), (60, 11)])
def test_minutes_to_index(minutes, index):
    assert config.minutes_to_index(minutes) == index
    assert config.minutes_to_step(minutes) == index + 1


@pytest.mark.parametrize("bad", [0, -5, 7, 62, 65, 70])
def test_invalid_horizon_is_rejected(bad):
    with pytest.raises(ValueError):
        config.minutes_to_index(bad)


def test_step_and_minutes_round_trip_for_all_12_steps():
    assert [config.step_to_minutes(s) for s in range(1, 13)] == list(range(5, 65, 5))
    assert all(config.minutes_to_step(config.step_to_minutes(s)) == s for s in range(1, 13))


def test_notebook_horizons_agree_with_config():
    """The notebook labels indices 0, 2, 5 as 5, 15, 30 minutes."""
    assert [config.minutes_to_index(m) for m in (5, 15, 30)] == [0, 2, 5]


# ------------------------------------------------------------------------------------------ scaler
def test_scaler_constants_round_to_the_documented_values():
    assert round(config.SCALER_MEAN, 3) == 54.406 and round(config.SCALER_STD, 3) == 19.494


def test_scaler_constants_live_in_config_only():
    """No other source file may hard-code the mean or std."""
    for path in (ROOT / "src").glob("*.py"):
        if path.name == "config.py":
            continue
        assert not re.search(r"54\.40|19\.49", path.read_text()), f"{path.name} hard-codes a scaler value"


def test_default_scaler_uses_config_constants():
    s = dl.StandardScaler()
    assert (s.mean, s.std) == (config.SCALER_MEAN, config.SCALER_STD)


def test_scaler_known_points_and_round_trip():
    s = dl.StandardScaler()
    assert s.transform(config.SCALER_MEAN) == pytest.approx(0.0)
    assert s.transform(config.SCALER_MEAN + config.SCALER_STD) == pytest.approx(1.0)
    x = np.array([0.0, 12.5, 55.0, 70.0])
    assert np.allclose(s.inverse_transform(s.transform(x)), x)
    t = torch.tensor([0.0, 33.3, 71.0])
    assert torch.allclose(s.inverse_transform(s.transform(t)), t, atol=1e-4)


def test_zero_speed_is_z_scored_like_any_other_value():
    """Missing readings (0) are fed to the models as -mean/std, exactly as in training."""
    assert dl.StandardScaler().transform(0.0) == pytest.approx(-config.SCALER_MEAN / config.SCALER_STD)


def test_fit_train_inputs_matches_a_brute_force_computation():
    rng = np.random.default_rng(0)
    data = rng.uniform(0, 80, size=(60, 4, 2)).astype(np.float32)
    data[rng.random(data.shape) < 0.1] = 0                                   # some missing readings, kept in the stats
    train_t = np.arange(11, 40)
    rows = train_t[:, None] + np.arange(-11, 1)[None, :]
    x = data[rows, :, 0].astype(np.float64)
    s = dl.StandardScaler.fit_train_inputs(data, train_t)
    assert s.mean == pytest.approx(x.mean()) and s.std == pytest.approx(x.std())


# ---------------------------------------------------------------------------------------- the split
def test_split_sizes_match_the_notebook_for_metr_la():
    st = dl.split_starts(34272)
    assert [len(st[k]) for k in ("train", "val", "test")] == [23974, 3425, 6850]


def test_split_is_chronological_contiguous_and_inside_the_data():
    n = 34272
    st = dl.split_starts(n)
    t = np.concatenate([st["train"], st["val"], st["test"]])
    assert (np.diff(t) == 1).all()                                           # contiguous, in time order, no shuffling
    assert t[0] == config.SEQ_IN - 1 and t[-1] + config.SEQ_OUT == n - 1     # first input row 0, last target row n-1
    assert st["train"].max() < st["val"].min() and st["val"].max() < st["test"].min()


def test_time_of_day_values():
    ts = pd.DatetimeIndex(["2012-03-01 00:00", "2012-03-01 12:00", "2012-03-01 23:55"])
    assert np.allclose(dl.time_of_day(ts), [0.0, 0.5, 287 / 288])


def test_time_grid_matches_the_documented_period():
    g = dl.metr_la_timestamps(34272)
    assert str(g[0]) == "2012-03-01 00:00:00" and str(g[-1]) == "2012-06-27 23:55:00"


def test_window_dataset_shapes_and_alignment():
    rng = np.random.default_rng(1)
    data = rng.uniform(10, 70, size=(50, 5, 2)).astype(np.float32)
    data[..., 1] = np.linspace(0, 0.9, 50)[:, None]
    sc = dl.StandardScaler(50.0, 10.0)
    ds = dl.WindowDataset(data, np.array([11, 20]), sc)
    x, y = ds[1]                                                             # window ending at t = 20
    assert x.shape == (12, 5, 2) and y.shape == (12, 5)
    assert np.allclose(x[..., 0].numpy(), (data[9:21, :, 0] - 50.0) / 10.0, atol=1e-6)    # inputs t-11..t, z-scored
    assert np.allclose(x[..., 1].numpy(), data[9:21, :, 1])                              # time of day untouched
    assert np.allclose(y.numpy(), data[21:33, :, 0])                                     # targets t+1..t+12, in mph


# --------------------------------------------------------------------------------- masked metrics
Y = torch.tensor([[0., 60.], [50., 0.]])
P = torch.tensor([[10., 58.], [47., 30.]])


def test_masked_mae_ignores_zero_targets():
    assert ev.masked_mae(P, Y).item() == pytest.approx(2.5)                  # mean(|58-60|, |47-50|)


def test_masked_rmse_ignores_zero_targets():
    assert ev.masked_rmse(P, Y).item() == pytest.approx(np.sqrt((4 + 9) / 2))


def test_changing_predictions_at_missing_targets_changes_nothing():
    P2 = P.clone(); P2[Y == 0] = 999.0
    assert ev.masked_mae(P2, Y).item() == pytest.approx(ev.masked_mae(P, Y).item())
    assert ev.masked_rmse(P2, Y).item() == pytest.approx(ev.masked_rmse(P, Y).item())


def test_masked_mape_is_relative_to_the_true_speed_and_skips_zeros():
    y, p = torch.tensor([[100., 0.]]), torch.tensor([[90., 5.]])
    assert ev.masked_mape(p, y).item() == pytest.approx(0.10)


def test_all_missing_slice_scores_zero_so_valid_targets_must_be_checked():
    """Documented trap (kept for parity with the notebook): no valid target -> metric 0.0, not NaN."""
    y = torch.zeros(3, 4)
    assert ev.masked_mae(torch.ones(3, 4), y).item() == 0.0
    table = ev.metrics_by_step(torch.ones(2, 12, 3), torch.zeros(2, 12, 3))
    assert (table["valid_targets"] == 0).all()                               # ...which this column exposes


def test_metrics_by_step_rows_are_5_to_60_minutes_and_index_the_right_step():
    labels = torch.full((4, 12, 3), 50.0)
    preds = labels + torch.arange(1, 13, dtype=torch.float32)[None, :, None]    # error at step s is exactly s mph
    t = ev.metrics_by_step(preds, labels)
    assert list(t["minutes"]) == list(range(5, 65, 5)) and np.allclose(t["mae"], np.arange(1, 13))
    assert ev.at_minutes(t, 15)["mae"] == pytest.approx(3.0)                 # 15 min = step 3
    assert ev.at_minutes(t, 30)["mae"] == pytest.approx(6.0)
    assert ev.at_minutes(t, 60)["mae"] == pytest.approx(12.0)
    assert ev.at_minutes(t, 60)["rmse"] == pytest.approx(12.0)


def test_overall_metrics_average_over_all_12_steps():
    labels = torch.full((2, 12, 3), 40.0)
    preds = labels + torch.arange(1, 13, dtype=torch.float32)[None, :, None]
    assert ev.overall_metrics(preds, labels)["mae"] == pytest.approx(6.5)


# ------------------------------------------------------------------------------- model loading
@pytest.mark.parametrize("name", config.MODEL_NAMES)
def test_saved_weights_load_strictly_and_match_the_notebook_parameter_count(name):
    model = md.load_model(name)
    assert not model.training
    assert md.count_parameters(model) == EXPECTED_PARAMS[name]


@pytest.mark.parametrize("name", config.MODEL_NAMES)
def test_input_and_output_shapes(name):
    model = md.load_model(name)
    x = torch.randn(3, config.SEQ_IN, config.N_SENSORS, config.IN_DIM)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (3, config.SEQ_OUT, config.N_SENSORS) and torch.isfinite(y).all()


@pytest.mark.parametrize("name", config.MODEL_NAMES)
def test_a_window_scored_alone_equals_the_same_window_in_a_batch(name):
    model = md.load_model(name)
    torch.manual_seed(0)
    x = torch.randn(4, config.SEQ_IN, config.N_SENSORS, config.IN_DIM)
    with torch.no_grad():
        torch.manual_seed(5); batch = model(x)
        torch.manual_seed(5); alone = model(x[2:3])
    assert torch.allclose(batch[2], alone[0], atol=1e-4)


@pytest.mark.parametrize("name", ["lstm", "tgcn", "tgcn_v2"])
def test_non_mtgnn_models_are_deterministic(name):
    model = md.load_model(name)
    x = torch.randn(2, config.SEQ_IN, config.N_SENSORS, config.IN_DIM)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))


def test_mtgnn_is_reproducible_with_a_fixed_seed():
    model = md.load_model("mtgnn")
    x = torch.randn(2, config.SEQ_IN, config.N_SENSORS, config.IN_DIM)
    with torch.no_grad():
        torch.manual_seed(3); a = model(x)
        torch.manual_seed(3); b = model(x)
    assert torch.equal(a, b)


def test_graph_matrices_are_stored_in_the_weights():
    """That is why T-GCN / T-GCN v2 can be loaded without the raw adjacency file."""
    assert "L" in torch.load(config.MODELS_DIR / "tgcn.pt", map_location="cpu", weights_only=True)
    v2 = torch.load(config.MODELS_DIR / "tgcn_v2.pt", map_location="cpu", weights_only=True)
    assert {"P_fwd", "P_bwd"} <= set(v2)


def test_load_model_refuses_incomplete_weights(tmp_path):
    state = torch.load(config.MODELS_DIR / "lstm.pt", map_location="cpu", weights_only=True)
    state.pop(next(iter(state)))
    torch.save(state, tmp_path / "broken.pt")
    with pytest.raises(RuntimeError):
        md.load_model("lstm", weights_path=tmp_path / "broken.pt")


class _NotATensor:
    pass


def test_load_model_refuses_files_that_contain_code_objects(tmp_path):
    torch.save({"x": _NotATensor()}, tmp_path / "evil.pt")
    with pytest.raises(Exception):
        md.load_model("lstm", weights_path=tmp_path / "evil.pt")


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError):
        md.build_model("gpt")


NOTEBOOK = next((p for p in (ROOT / "traffic_predictor.ipynb", ROOT.parent / "traffic_predictor" / "traffic_predictor.ipynb")
                 if p.is_file()), ROOT / "traffic_predictor.ipynb")   # Student 3's notebook, read only


@pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebook not present")
def test_model_code_still_matches_the_notebook():
    """Fails when the notebook's architecture is edited, i.e. when src/models.py would be out of date."""
    nb = json.load(open(NOTEBOOK))
    src = {i: "".join(nb["cells"][i]["source"]) for i in (36, 44, 46, 52, 57)}

    def defs(code, stop):
        code = code[:code.index(stop)] if stop in code else code
        return {n.name: ast.dump(n) for n in ast.parse(code).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}

    nb_defs = {}
    for i, stop in ((36, "lstm = LSTMBaseline()"), (44, "\n\x00"), (46, "tgcn = TGCN(A_road)"),
                    (52, "tgcn2 = TGCNv2(A_road)"), (57, "mtgnn = MTGNN(")):
        nb_defs.update(defs(src[i], stop))
    mine = {n.name: ast.dump(n) for n in ast.parse((ROOT / "src" / "models.py").read_text()).body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    assert set(nb_defs) == {"LSTMBaseline", "tgcn_adjacency", "TGCN", "random_walk", "DiffusionConv", "DCGRUCell",
                            "TGCNv2", "GraphLearner", "MixProp", "DilatedInception", "MTGNN"}
    for name, dump in nb_defs.items():
        assert mine[name] == dump, f"{name} differs from the notebook"


# ------------------------------------------------------------------------------ inference function
def test_build_input_shape_scaling_and_time_of_day():
    speeds = np.full((12, 207), 54.405928307729845)
    x = fc.build_input(speeds, "2012-06-05 08:00")
    assert x.shape == (1, 12, 207, 2) and x.dtype == torch.float32
    assert torch.allclose(x[..., 0], torch.zeros(1, 12, 207), atol=1e-5)             # the mean maps to z = 0
    expected = (8 * 12 - 11 + np.arange(12)) / 288                                    # 07:05 ... 08:00
    assert np.allclose(x[0, :, 0, 1].numpy(), expected, atol=1e-6)


def test_build_input_time_of_day_wraps_at_midnight():
    x = fc.build_input(np.full((12, 207), 60.0), "2012-06-06 00:15")                   # inputs span 23:20 .. 00:15
    tod = x[0, :, 0, 1].numpy()
    assert tod[0] == pytest.approx(23 / 24 + 20 / 1440, abs=1e-6) and tod[-1] == pytest.approx(15 / 1440, abs=1e-6)
    assert (np.diff(tod)[:7] > 0).all() and np.diff(tod)[7] < 0                        # jumps back to ~0 after 23:55


@pytest.mark.parametrize("bad", [np.zeros((11, 207)), np.zeros((12, 206)), np.zeros((207,))])
def test_build_input_rejects_wrong_shapes(bad):
    with pytest.raises(ValueError):
        fc.build_input(bad, "2012-06-05 08:00")


def test_build_input_rejects_nan():
    x = np.full((12, 207), 60.0); x[3, 4] = np.nan
    with pytest.raises(ValueError):
        fc.build_input(x, "2012-06-05 08:00")


def test_build_input_equals_the_training_pipeline_for_the_same_window():
    rng = np.random.default_rng(2)
    T = 40
    speed = rng.uniform(0, 75, size=(T, 207)).astype(np.float32)
    stamps = dl.metr_la_timestamps(T)
    data = np.stack([speed, np.tile(dl.time_of_day(stamps)[:, None], (1, 207))], -1).astype(np.float32)
    t = 25
    x_train, _ = dl.WindowDataset(data, np.array([t]), dl.StandardScaler())[0]
    x_infer = fc.build_input(speed[t - 11:t + 1], stamps[t])[0]
    assert torch.allclose(x_train, x_infer, atol=1e-5)


@pytest.mark.parametrize("name", ["lstm", "mtgnn"])
def test_predict_window_returns_12_by_207_speeds_in_mph(name):
    model = md.load_model(name)
    rng = np.random.default_rng(3)
    out = fc.predict_window(model, rng.uniform(30, 70, (12, 207)), "2012-06-05 08:00")
    assert out.shape == (12, 207) and np.isfinite(out).all()
    assert 0 < out.mean() < 120                                                        # plausible mph, not z-scores


def test_predict_window_is_the_inverse_scaled_model_output():
    model = md.load_model("lstm")
    speeds = np.random.default_rng(4).uniform(30, 70, (12, 207))
    got = fc.predict_window(model, speeds, "2012-06-05 17:30")
    with torch.no_grad():
        want = dl.StandardScaler().inverse_transform(model(fc.build_input(speeds, "2012-06-05 17:30")))[0].numpy()
    assert np.allclose(got, want, atol=1e-5)


def test_speeds_at_horizon_picks_the_right_row():
    forecast = np.tile(np.arange(1, 13)[:, None] * 5.0, (1, 207))                       # row k holds (k+1)*5
    assert (fc.speeds_at_horizon(forecast, 15) == 15).all()
    assert (fc.speeds_at_horizon(forecast, 30) == 30).all()
    assert (fc.speeds_at_horizon(forecast, 60) == 60).all()
    with pytest.raises(ValueError):
        fc.speeds_at_horizon(forecast, 65)


class _ConstantZ(torch.nn.Module):
    def forward(self, x):                                                              # predicts z = 0 everywhere
        return torch.zeros(x.shape[0], config.SEQ_OUT, x.shape[2])


def test_predict_windows_shapes_and_inverse_scaling():
    data = np.random.default_rng(5).uniform(10, 70, size=(60, 6, 2)).astype(np.float32)
    sc = dl.StandardScaler(50.0, 10.0)
    starts = np.arange(11, 30)
    ds = dl.WindowDataset(data, starts, sc)
    preds, labels = ev.predict_windows(_ConstantZ(), ds, sc, batch_size=8)
    assert preds.shape == labels.shape == (len(starts), 12, 6)
    assert torch.allclose(preds, torch.full_like(preds, 50.0))                          # z = 0  ->  the mean, in mph
    assert np.allclose(labels[3].numpy(), data[starts[3] + 1:starts[3] + 13, :, 0])    # targets stay raw mph
    p2, _ = ev.predict_windows(_ConstantZ(), ds, sc, batch_size=8, limit=5)
    assert len(p2) == 5


# --------------------------------------------------------------------------------- model selection
def _val(rows):
    return pd.DataFrame(rows, columns=["mae_all", "mae_60", "rmse_all", "ms_single"],
                        index=["a", "b", "c"])


def test_selection_picks_the_lowest_validation_mae_when_the_gap_is_large():
    sel = ev.select_model(_val([[3.0, 4.0, 6.0, 5.0], [2.7, 4.5, 7.0, 90.0], [3.5, 4.0, 5.0, 1.0]]))
    assert sel["selected"] == "b" and sel["contenders"] == ["b"]
    assert sel["gap_best_to_second_mph"] == pytest.approx(0.3)


def test_selection_breaks_ties_by_60_minute_mae_then_rmse_then_speed():
    close = _val([[2.80, 4.10, 6.0, 5.0], [2.78, 4.30, 6.1, 5.0], [3.50, 3.0, 5.0, 1.0]])    # a and b within 0.05
    assert ev.select_model(close)["selected"] == "a"                                          # better 60-min MAE
    same60 = _val([[2.80, 4.10, 6.2, 5.0], [2.78, 4.10, 6.1, 5.0], [3.50, 3.0, 5.0, 1.0]])
    assert ev.select_model(same60)["selected"] == "b"                                         # then better RMSE
    same_rmse = _val([[2.80, 4.10, 6.1, 9.0], [2.78, 4.10, 6.1, 5.0], [3.50, 3.0, 5.0, 1.0]])
    assert ev.select_model(same_rmse)["selected"] == "b"                                      # then faster


def test_selection_function_only_sees_validation_columns():
    import inspect
    assert not re.search(r"test", inspect.getsource(ev.select_model).split('"""')[2])         # no test-set access in the code


# ------------------------------------------------------------------------------ real data (optional)
@needs_data
def test_real_metr_la_matches_documented_statistics():
    data = dl.load_metr_la()
    assert data.shape == (34272, 207, 2) and data.dtype == np.float32
    assert int((data[..., 0] == 0).sum()) == 575302                                          # data README: 575,302 missing
    st = dl.split_starts(len(data))
    s = dl.StandardScaler.fit_train_inputs(data, st["train"])
    assert s.mean == pytest.approx(config.SCALER_MEAN, abs=1e-9) and s.std == pytest.approx(config.SCALER_STD, abs=1e-9)


@needs_data
def test_inference_input_equals_the_dataset_input_on_a_real_window():
    data = dl.load_metr_la()
    t = int(dl.split_starts(len(data))["val"][100])
    x_train, _ = dl.WindowDataset(data, np.array([t]), dl.StandardScaler())[0]
    x_infer = fc.build_input(data[t - 11:t + 1, :, 0], dl.metr_la_timestamps(len(data))[t])[0]
    assert torch.allclose(x_train, x_infer, atol=1e-5)


# ---------------------------------------------------------- loading interface and predict_traffic
SPEEDS = np.random.default_rng(7).uniform(30, 70, (12, 207))
STAMP = "2012-06-05 08:00"


def test_load_model_accepts_name_file_name_and_full_path():
    a, b, c = (md.load_model(n) for n in ("mtgnn", "mtgnn.pt", str(config.MODELS_DIR / "mtgnn.pt")))
    for pa, pb, pc in zip(a.parameters(), b.parameters(), c.parameters()):
        assert torch.equal(pa, pb) and torch.equal(pa, pc)


def test_auto_device_resolves_and_explicit_cuda_without_gpu_fails_clearly():
    assert md.resolve_device("cpu").type == "cpu"
    assert md.resolve_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no GPU"):
            md.load_model("mtgnn", device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU in this environment")
def test_selected_model_loads_and_predicts_on_gpu_close_to_cpu():
    cpu = fc.predict_traffic(SPEEDS, STAMP, model=md.load_model("mtgnn", device="cpu"))
    gpu = fc.predict_traffic(SPEEDS, STAMP, model=md.load_model("mtgnn", device="cuda"))
    assert gpu.shape == cpu.shape and np.abs(gpu - cpu).max() < 0.5          # different RNG streams, same weights


def test_default_model_is_the_one_selected_on_validation():
    sel = ROOT / "results" / "selection.json"
    if not sel.is_file():
        pytest.skip("results/selection.json not generated yet")
    assert json.load(open(sel))["selected"] == config.DEFAULT_MODEL


def test_predict_traffic_full_forecast_and_horizon_selection():
    full = fc.predict_traffic(SPEEDS, STAMP)
    assert full.shape == (12, 207) and np.isfinite(full).all()
    for minutes in (5, 15, 30, 60):
        part = fc.predict_traffic(SPEEDS, STAMP, horizon_minutes=minutes)
        assert part.shape == (207,) and np.array_equal(part, full[config.minutes_to_index(minutes)])


def test_predict_traffic_is_repeatable_and_leaves_the_global_rng_alone():
    a = fc.predict_traffic(SPEEDS, STAMP)
    b = fc.predict_traffic(SPEEDS, STAMP)
    assert np.array_equal(a, b)                                              # fixed seed -> identical output
    torch.manual_seed(123); expected = torch.rand(1)
    torch.manual_seed(123); fc.predict_traffic(SPEEDS, STAMP); after = torch.rand(1)
    assert torch.equal(expected, after)                                      # the caller's random state is untouched


def test_predict_traffic_matches_predict_window_with_the_same_seed():
    model = md.load_model("mtgnn")
    torch.manual_seed(config.DEFAULT_SEED)
    want = fc.predict_window(model, SPEEDS, STAMP)
    assert np.array_equal(fc.predict_traffic(SPEEDS, STAMP, model=model), want)


def test_predict_traffic_accepts_other_models_by_name_and_caches_loads():
    out = fc.predict_traffic(SPEEDS, STAMP, model="lstm.pt")
    assert out.shape == (12, 207)
    assert ("lstm.pt", "cpu") in fc._CACHE
    before = len(fc._CACHE)
    fc.predict_traffic(SPEEDS, STAMP, model="lstm.pt")
    assert len(fc._CACHE) == before                                          # second call reused the loaded model


def test_predict_traffic_rejects_bad_input_and_bad_horizon():
    with pytest.raises(ValueError):
        fc.predict_traffic(SPEEDS[:11], STAMP)
    with pytest.raises(ValueError):
        fc.predict_traffic(SPEEDS, STAMP, horizon_minutes=65)
