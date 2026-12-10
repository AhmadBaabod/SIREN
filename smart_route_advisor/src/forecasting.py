"""Inference helpers: turn the last hour of sensor speeds into a forecast of the next hour.

``predict_traffic`` is the call the rest of SIREN uses (route advisor, app). Nothing here trains or changes a model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .config import DEFAULT_MODEL, DEFAULT_SEED, N_SENSORS, SEQ_IN, SEQ_OUT, STEP_MINUTES, minutes_to_index
from .data_loader import StandardScaler, time_of_day
from .models import load_model, resolve_device

scaler = StandardScaler()          # the constants of config.py; every saved model was trained with these


def build_input(speeds_mph, last_timestamp) -> torch.Tensor:
    """Model input (1, 12, N, 2) from the last 12 speed readings.

    speeds_mph      (12, N) speeds in mph for the 12 most recent 5-minute steps, oldest first.
                    0 means "no reading" and is fed as 0 mph, exactly as during training (the notebook
                    z-scores zeros too; the models learned to treat that value as "missing").
    last_timestamp  time of the NEWEST row. The 12 timestamps are derived from it, 5 minutes apart.
    """
    x = np.asarray(speeds_mph, dtype=np.float32)
    if x.shape != (SEQ_IN, N_SENSORS):
        raise ValueError(f"speeds must have shape ({SEQ_IN}, {N_SENSORS}), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("speeds contain NaN/inf; mark missing readings as 0")
    stamps = pd.Timestamp(last_timestamp) - pd.to_timedelta(np.arange(SEQ_IN - 1, -1, -1) * STEP_MINUTES, unit="min")
    tod = np.tile(time_of_day(stamps)[:, None], (1, N_SENSORS)).astype(np.float32)
    feats = np.stack([scaler.transform(x), tod], axis=-1).astype(np.float32)
    return torch.from_numpy(feats)[None]


def _device_of(model) -> torch.device:
    return next(model.parameters()).device


def predict_window(model, speeds_mph, last_timestamp, device: str | torch.device | None = None) -> np.ndarray:
    """Forecast for one window: (12, N) speeds in mph for the next 5, 10, ..., 60 minutes (row 0 = +5 min).

    Values are the model's raw output converted to mph. They are NOT clipped: a forecast can come out near or below
    zero, and callers (the route advisor) must treat such values as invalid. ``device`` defaults to the model's own.
    MTGNN's graph noise makes repeated calls differ slightly unless the torch seed is fixed; ``predict_traffic`` does that.
    """
    model.eval()
    dev = _device_of(model) if device is None else torch.device(device)
    with torch.no_grad():
        out = scaler.inverse_transform(model(build_input(speeds_mph, last_timestamp).to(dev)))
    return out[0].cpu().numpy()


def speeds_at_horizon(forecast: np.ndarray, minutes: int) -> np.ndarray:
    """The (N,) speeds a given number of minutes ahead, picked from a ``predict_window`` result."""
    if forecast.shape[0] != SEQ_OUT:
        raise ValueError(f"forecast must have {SEQ_OUT} rows, got {forecast.shape}")
    return forecast[minutes_to_index(minutes)]


def load_forecaster(name: str = DEFAULT_MODEL, device: str | torch.device = "auto"):
    """Load a saved model by name or file name ("mtgnn" or "mtgnn.pt"); CPU or GPU, ``device="auto"`` picks."""
    return load_model(name, device=resolve_device(device))


_CACHE: dict = {}


def predict_traffic(input_window, last_timestamp, horizon_minutes: int | None = None, model=None,
                    device: str | torch.device = "auto", seed: int = DEFAULT_SEED) -> np.ndarray:
    """THE inference call for the rest of SIREN: last hour of speeds in, forecast speeds out.

    input_window     (12, 207) speeds in mph, oldest row first, sensors in ``data/processed/sensors.csv`` order
                     (``model_index``). 0 = no reading.
    last_timestamp   time of the NEWEST row (needed for the time-of-day input).
    horizon_minutes  None -> the full (12, 207) forecast for +5 ... +60 min; or one of 5, 10, ..., 60 -> (207,).
    model            a loaded model, or a name/file ("mtgnn", "mtgnn.pt"). Default: ``config.DEFAULT_MODEL``,
                     loaded once and cached.
    seed             fixes MTGNN's inference-time graph noise for this call only; the global torch RNG state is
                     restored afterwards. The same input and seed give the same output on one device (CPU and GPU
                     draw different random numbers, so they can differ by a few thousandths of a mph).

    Output is in mph and unclipped (may be <= 0): validate before dividing by it.
    """
    if model is None or isinstance(model, str):
        key = (model or DEFAULT_MODEL, str(resolve_device(device)))
        if key not in _CACHE:
            _CACHE[key] = load_model(key[0], device=key[1])
        model = _CACHE[key]
    dev = _device_of(model)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        forecast = predict_window(model, input_window, last_timestamp, dev)
    return forecast if horizon_minutes is None else speeds_at_horizon(forecast, horizon_minutes)
