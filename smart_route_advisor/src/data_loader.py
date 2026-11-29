"""METR-LA loading, chronological split, speed scaler and window dataset.

Reproduces the notebook's data pipeline (parts B-C) without PyTorch Geometric Temporal or ``metr-la.h5``:
the speeds come from ``node_values.npy`` (inside ``METR-LA.zip``), the 5-minute time grid is rebuilt from
``config.METR_LA_START`` and cross-checked against the time-of-day column stored in that same file.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import (METR_LA_START, N_SENSORS, RAW_DIR, SCALER_MEAN, SCALER_STD, SEQ_IN, SEQ_OUT,
                     STEP_MINUTES, TEST_RATIO, TRAIN_RATIO)


# --------------------------------------------------------------------------------------------- data
def time_of_day(timestamps) -> np.ndarray:
    """Fraction of the day in [0, 1) for each timestamp: 00:00 -> 0.0, 12:00 -> 0.5, 23:55 -> 0.99652."""
    idx = pd.DatetimeIndex(timestamps).values
    return (idx - idx.astype("datetime64[D]")) / np.timedelta64(1, "D")


def metr_la_timestamps(num_steps: int) -> pd.DatetimeIndex:
    """The 5-minute grid of METR-LA (no gaps, as the notebook asserts)."""
    return pd.date_range(METR_LA_START, periods=num_steps, freq=f"{STEP_MINUTES}min")


def _read_node_values(raw_dir: Path) -> np.ndarray:
    npy, zpath = raw_dir / "node_values.npy", raw_dir / "METR-LA.zip"
    if npy.is_file():
        return np.load(npy)
    if not zpath.is_file():
        from .graph_builder import ensure_raw          # downloads the GitHub mirror of METR-LA.zip
        zpath = ensure_raw("METR-LA.zip", raw_dir)
    with zipfile.ZipFile(zpath) as z:
        return np.load(io.BytesIO(z.read("node_values.npy")))


def load_metr_la(raw_dir: Path | str = RAW_DIR) -> np.ndarray:
    """(T, 207, 2) float32 array: [speed in mph (0 = missing), time of day], like the notebook's ``data``."""
    raw = _read_node_values(Path(raw_dir))
    if raw.ndim != 3 or raw.shape[1:] != (N_SENSORS, 2):
        raise ValueError(f"unexpected node_values shape {raw.shape}")
    tod = np.tile(time_of_day(metr_la_timestamps(len(raw)))[:, None], (1, N_SENSORS))
    if not np.allclose(tod, raw[..., 1]):
        raise ValueError("time-of-day column in node_values.npy does not match the 5-minute grid from "
                         f"{METR_LA_START}; the time grid assumption is wrong")
    return np.stack([raw[..., 0], tod], axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------------------- the split
def split_starts(num_steps: int) -> dict[str, np.ndarray]:
    """Index t of the LAST INPUT step of every window, split chronologically by window (DCRNN protocol).

    Window t uses inputs t-11..t and targets t+1..t+12. Train < validation < test in time; nothing is shuffled.
    For METR-LA (34,272 steps) this gives 23,974 / 3,425 / 6,850 windows.
    """
    t = np.arange(SEQ_IN - 1, num_steps - SEQ_OUT)
    n = len(t)
    n_test, n_train = round(n * TEST_RATIO), round(n * TRAIN_RATIO)
    n_val = n - n_test - n_train
    return {"train": t[:n_train], "val": t[n_train:n_train + n_val], "test": t[-n_test:]}


def target_rows(t: np.ndarray) -> np.ndarray:
    """(windows, 12) time indices of the 12 target steps of each window."""
    return t[:, None] + np.arange(1, SEQ_OUT + 1)[None, :]


# ---------------------------------------------------------------------------------------- the scaler
class StandardScaler:
    """z-score for speeds in mph. Defaults are the constants in ``config`` (the ones the weights were trained with)."""

    def __init__(self, mean: float = SCALER_MEAN, std: float = SCALER_STD):
        self.mean, self.std = float(mean), float(std)

    @classmethod
    def fit_train_inputs(cls, data: np.ndarray, train_t: np.ndarray) -> "StandardScaler":
        """Mean/std of the speed over every TRAIN input window, zeros included (DCRNN/MTGNN, and the notebook).

        Computed from per-step window counts so the 24k x 12 x 207 windows never have to be materialised.
        """
        count = np.bincount((train_t[:, None] + np.arange(-SEQ_IN + 1, 1)[None, :]).ravel(), minlength=len(data))
        s, w = data[..., 0].astype(np.float64), count[:, None]
        n = w.sum() * s.shape[1]
        mean = (w * s).sum() / n
        return cls(mean, np.sqrt((w * (s - mean) ** 2).sum() / n))

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse_transform(self, x):
        return x * self.std + self.mean


class WindowDataset(Dataset):
    """x: (12, N, 2) with z-scored speed; y: (12, N) speed in mph (0 = missing)."""

    def __init__(self, data: np.ndarray, starts: np.ndarray, scaler: StandardScaler):
        x = data.copy()
        x[..., 0] = scaler.transform(x[..., 0])
        self.x, self.y = torch.from_numpy(x), torch.from_numpy(data[..., 0].copy())
        self.starts = starts

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int):
        t = int(self.starts[i])
        return self.x[t - SEQ_IN + 1:t + 1], self.y[t + 1:t + 1 + SEQ_OUT]
