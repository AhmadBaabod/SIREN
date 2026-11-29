"""Masked metrics, prediction, per-horizon tables, timing and the model-selection rule.

The three metric functions are the notebook's (cell 26), unchanged: a target equal to 0 is a missing
reading and is ignored, so it is never scored as "traffic at 0 mph".
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from .config import NULL_VALUE, SEQ_OUT, STEP_MINUTES, minutes_to_index
from .data_loader import StandardScaler

# ----------------------------------------------------------------------- metrics (verbatim, cell 26)


def _mask(labels, null_val=NULL_VALUE):
    mask = (labels != null_val).float()
    return torch.nan_to_num(mask / torch.mean(mask))


def masked_mae(preds, labels, null_val=NULL_VALUE):
    return torch.mean(torch.nan_to_num(torch.abs(preds - labels) * _mask(labels, null_val)))


def masked_rmse(preds, labels, null_val=NULL_VALUE):
    return torch.sqrt(torch.mean(torch.nan_to_num((preds - labels) ** 2 * _mask(labels, null_val))))


def masked_mape(preds, labels, null_val=NULL_VALUE):
    loss = torch.abs(preds - labels) / labels * _mask(labels, null_val)
    return torch.mean(torch.nan_to_num(loss, posinf=0.0))


# ------------------------------------------------------------------------------------- prediction
def predict_windows(model, dataset, scaler: StandardScaler, batch_size: int = 64,
                    device: str | torch.device = "cpu", limit: int | None = None):
    """Predictions and targets in mph, both (windows, 12, N). Same as the notebook's ``predict``."""
    model.eval()
    n = len(dataset) if limit is None else min(limit, len(dataset))
    preds, ys = [], []
    with torch.no_grad():
        for a in range(0, n, batch_size):
            batch = [dataset[i] for i in range(a, min(a + batch_size, n))]
            xb = torch.stack([b[0] for b in batch]).to(device)
            preds.append(scaler.inverse_transform(model(xb)).cpu())
            ys.append(torch.stack([b[1] for b in batch]))
    return torch.cat(preds), torch.cat(ys)


# ------------------------------------------------------------------------------------------ tables
def metrics_by_step(preds, labels) -> pd.DataFrame:
    """One row per forecast step 1..12 (5..60 minutes): masked MAE, RMSE, MAPE %, share of valid targets."""
    rows = []
    for s in range(SEQ_OUT):
        p, y = preds[:, s], labels[:, s]
        rows.append({"step": s + 1, "minutes": (s + 1) * STEP_MINUTES,
                     "mae": masked_mae(p, y).item(), "rmse": masked_rmse(p, y).item(),
                     "mape_pct": 100 * masked_mape(p, y).item(),
                     "valid_targets": int((y != NULL_VALUE).sum())})
    return pd.DataFrame(rows)


def overall_metrics(preds, labels) -> dict:
    """Masked MAE / RMSE over all 12 steps together (what the notebook's training loop used for validation)."""
    return {"mae": masked_mae(preds, labels).item(), "rmse": masked_rmse(preds, labels).item()}


def at_minutes(per_step: pd.DataFrame, minutes: int) -> pd.Series:
    """The row of a ``metrics_by_step`` table for a horizon in minutes (uses the same step<->minutes mapping)."""
    return per_step.iloc[minutes_to_index(minutes)]


# ------------------------------------------------------------------------------------------ timing
def time_inference(model, example: torch.Tensor, repeats: int = 10, warmup: int = 2) -> dict:
    """Median wall-clock time of one forward pass for the given input batch, in milliseconds (current device)."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(example)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(example)
            times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(times)), "min_ms": float(np.min(times)), "repeats": repeats}


# ---------------------------------------------------------------------------------- model selection
TIE_MARGIN_MPH = 0.05
"""Declared BEFORE the evaluation was run: two models whose validation MAE differs by less than this (mph) are
treated as practically tied; a tie is then broken by (1) validation MAE at 60 min, (2) validation RMSE,
(3) single-window CPU inference time."""


def select_model(val: pd.DataFrame, margin: float = TIE_MARGIN_MPH) -> dict:
    """Choose a model from VALIDATION numbers only.

    ``val`` is indexed by model name with columns ``mae_all`` (12-step masked MAE), ``mae_60``, ``rmse_all`` and
    ``ms_single`` (inference time of one window). Test data never enters this function.
    """
    ranked = val.sort_values("mae_all")
    best = ranked.index[0]
    contenders = ranked.index[ranked["mae_all"] <= ranked.loc[best, "mae_all"] + margin].tolist()
    if len(contenders) == 1:
        chosen, rule = best, "lowest validation MAE (no other model within the tie margin)"
    else:
        chosen = val.loc[contenders].sort_values(["mae_60", "rmse_all", "ms_single"]).index[0]
        rule = (f"validation MAE within {margin} mph of the best for {contenders}; tie broken by validation "
                f"MAE at 60 min, then RMSE, then inference time")
    gap = (ranked["mae_all"].iloc[1] - ranked["mae_all"].iloc[0]) if len(ranked) > 1 else float("nan")
    return {"selected": chosen, "lowest_val_mae": best, "contenders": contenders, "rule": rule,
            "gap_best_to_second_mph": float(gap), "tie_margin_mph": margin,
            "ranking_by_val_mae": ranked.index.tolist()}
