# Recovery report: Phases 2 and 3 (Student 4; built in `traffic_predictor/`, now in `smart_route_advisor/`)

Status: **recovery complete.** Phase 4 has not been started.

## 1. Why and what was rebuilt
The sandbox was reset and the Phase 2/3 files were lost; no device folder was connected, so they could not be copied back.
Everything below was **rebuilt from source** (fresh clone of `AhmadBaabod/SIREN`, same methodology, same rules) and then
**re-run**. No number was typed in from the earlier run; no data file or result was edited to match.

Untouched: `traffic_predictor.ipynb`, `models/*.pt` (committed weights from the clone), `results.csv`, READMEs, REPORT.

| Phase | Rebuilt files |
|---|---|
| 2 | `src/__init__.py`, `src/graph_builder.py`, `tests/test_graph.py`, `data/processed/{sensors.csv, edges.csv, graph_validation_report.md}`, `requirements.txt` (+ networkx, pytest) |
| 3 | `src/{config,models,data_loader,evaluation,forecasting,evaluate_models}.py`, `tests/test_forecasting.py`, `results/{model_comparison, per_horizon_results, reproduction_check, mtgnn_noise_sensitivity, mtgnn_noise_sensitivity_summary}.csv`, `results/{run_info, selection}.json` |

## 2. Phase 2 results (re-run, all equal the reference values)
| Quantity | Reference | Rebuilt |
|---|---|---|
| Sensors | 207 | 207 |
| All-pairs edges (`distances_la_2012.csv`) | 11,546 | 11,546 |
| Forecast edges (`adj_mx.pkl`, off-diagonal) | 1,515 | 1,515 |
| Strongly connected components, all-pairs / forecast | 2 / 13 | 2 / 13 |
| Reachable ordered pairs, all-pairs / forecast | ~99.5% / ~93.8% | 99.5% / 93.8% |
| Sensor 717804 | no incoming edges (all-pairs) | in-degree 0, out-degree 8 |

Other report findings reproduced: 46 pairs with ratio < 1, 8,356 reverse edges (20 with equal distance),
triangle test 99.96% / 99.87%, largest detour saving 1.03%. Raw files are verified against pinned SHA-256 values.

## 3. Phase 3 results (re-run on CPU, torch 2.15.0, seed 0)
Selection rule unchanged: lowest validation MAE, tie margin 0.05 mph. **Selected: MTGNN** (decided before looking at test;
gap to runner-up 0.094 mph, so no tie).

| Model | Params | Val MAE (12 steps) | Test MAE 15 / 30 / 60 min | Test RMSE 15 / 30 / 60 min |
|---|---|---|---|---|
| MTGNN | 402,284 | **2.7439** | 2.690 / 3.052 / 3.491 | 5.163 / 6.153 / 7.173 |
| T-GCN v2 | 373,313 | 2.8375 | 2.739 / 3.159 / 3.705 | 5.294 / 6.452 / 7.722 |
| LSTM | 51,468 | 3.2911 | 3.010 / 3.620 / 4.488 | 5.898 / 7.257 / 8.963 |
| T-GCN | 13,644 | 3.7133 | 3.451 / 4.016 / 4.899 | 6.344 / 7.605 / 9.225 |

Reproduction check against the committed `results.csv`: max |difference| 0.001 mph (MTGNN 0.001, others 0.000).

## 4. MTGNN inference-noise sensitivity (seeds 0-4)
Measures only the random graph noise MTGNN adds at inference time. It is **not** training-seed variance (one trained model).
| Split | Metric | Mean | Std | Min-max |
|---|---|---|---|---|
| Validation | MAE all steps | 2.7439 | 0.0001 | 2.7438-2.7441 |
| Test | MAE 15 min | 2.6896 | 0.0001 | 2.6894-2.6897 |
| Test | MAE 30 min | 3.0518 | 0.0002 | 3.0515-3.0519 |
| Test | MAE 60 min | 3.4902 | 0.0003 | 3.4899-3.4906 |

Spread is below 0.001 mph. Seed 0 repeated on val and test is bit-identical to the main run.

## 5. Comparison with previous results
Every reference number matched to the printed precision (validation ranking and values, MTGNN test MAE/RMSE,
parameter counts, sensitivity means and std, spread < 0.001). **No differences were found.**
Observed but not a difference in results: the all-step test MAE mean of the sensitivity run is 3.0186 (not in the
reference list, recorded here for completeness).

## 6. Tests
`python -m pytest tests` -> **110 passed, 1 skipped** (same count as before: 34 graph + 76 forecasting, 1 GPU test skipped
because this machine has no GPU). Checks on an isolated copy (originals untouched), each makes tests fail as intended:
- scaler mean changed -> failure; 15-minute index off by one -> 8 failures; LSTM hidden size changed (architecture mismatch
  with the weights and the notebook) -> 8 failures. Restoring the files gives all-pass again.
- Deterministic seeded inference (`predict_traffic` repeatable, global RNG restored), strict loading of all four weight files,
  corrupt or code-carrying weight files refused, and the notebook-vs-`models.py` AST comparison are all covered by tests.

## 7. Exact commands (run from `smart_route_advisor/` in the repository)
```
pip install --break-system-packages torch numpy pandas networkx pytest matplotlib
python -m src.graph_builder                     # Phase 2: downloads raw files, writes data/processed/*
python -m src.evaluate_models                   # Phase 3: ~10 min on 2 CPU cores, writes results/*
python -m src.evaluate_models --quick 64 --noise-seeds 2   # smoke test, writes nothing
python -m pytest tests -q
```

## 8. Where the restored copy is
At the time: a full copy in the working session's outputs. In the repository this work now lives in `smart_route_advisor/` (see its README).
