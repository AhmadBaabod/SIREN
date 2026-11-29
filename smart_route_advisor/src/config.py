"""Constants shared by every forecasting module (Student 4, Phase 3).

Everything the saved models depend on lives here and ONLY here: window lengths, split ratios,
the speed scaler, the horizon <-> step mapping and the file locations. They mirror the notebook
``traffic_predictor.ipynb`` (parts B-C); change them there and the saved weights stop matching.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # .../smart_route_advisor
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# ------------------------------------------------------------------------------------ data layout
N_SENSORS = 207
IN_DIM = 2                      # per sensor and time step: [z-scored speed, time of day in 0..1)
SEQ_IN = 12                     # 12 input steps  = 1 hour of history
SEQ_OUT = 12                    # 12 output steps = 1 hour ahead
STEP_MINUTES = 5                # one step = 5 minutes
STEPS_PER_DAY = 24 * 60 // STEP_MINUTES              # 288
METR_LA_START = "2012-03-01 00:00"                   # first time step; 34,272 steps -> last is 2012-06-27 23:55
NULL_VALUE = 0.0                # a speed of exactly 0 means "sensor sent nothing", never a real 0 mph

# Chronological split BY WINDOW (DCRNN protocol): first 70% train, next 10% validation, last 20% test.
TRAIN_RATIO = 0.7
TEST_RATIO = 0.2

# ------------------------------------------------------------------------------------------ scaler
# Speed z-score used by every saved model: (mph - SCALER_MEAN) / SCALER_STD.
# Fitted on the TRAIN input windows only, zeros (missing readings) included, as in the notebook.
# Full precision so the saved weights see exactly the inputs they were trained on; rounded they are
# 54.406 and 19.494 mph. `evaluate_models.py` re-fits them from the data and fails if they drift.
SCALER_MEAN = 54.405928307729845
SCALER_STD = 19.493739276634443

# ------------------------------------------------------------------------------------------ models
MODEL_NAMES = ("lstm", "tgcn", "tgcn_v2", "mtgnn")   # file stems in models/  (<name>.pt = best weights)
DEFAULT_MODEL = "mtgnn"          # selected in Phase 3 by lowest VALIDATION MAE (results/selection.json; a test keeps them in sync)
DEFAULT_SEED = 0                 # torch seed for MTGNN's inference-time graph noise, so a call is repeatable
MODEL_LABELS = {"lstm": "LSTM", "tgcn": "T-GCN", "tgcn_v2": "T-GCN v2", "mtgnn": "MTGNN"}

# ----------------------------------------------------------------------------------------- horizons
REPORT_MINUTES = (15, 30, 60)   # horizons reported in the comparison tables


def minutes_to_step(minutes: int) -> int:
    """Forecast step number (1..12) for a horizon in minutes: 5 -> 1, 15 -> 3, 30 -> 6, 60 -> 12."""
    if minutes % STEP_MINUTES != 0 or not STEP_MINUTES <= minutes <= SEQ_OUT * STEP_MINUTES:
        raise ValueError(f"horizon must be a multiple of {STEP_MINUTES} between {STEP_MINUTES} and "
                         f"{SEQ_OUT * STEP_MINUTES} minutes, got {minutes}")
    return minutes // STEP_MINUTES


def minutes_to_index(minutes: int) -> int:
    """Position in the 12-step model output (0-based): 15 min -> 2, 30 min -> 5, 60 min -> 11."""
    return minutes_to_step(minutes) - 1


def step_to_minutes(step: int) -> int:
    return step * STEP_MINUTES
