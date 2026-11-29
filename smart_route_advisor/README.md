# Smart Route Advisor (Student 4)

Traffic-forecast model selection, a **Sensor-Network Smart Route Advisor** and an interactive Streamlit demo, built on METR-LA.

> **SIREN is currently a sensor-network demonstration using historical METR-LA data. It is not a live traffic service or real GPS navigation system.**

## What is here
| Part | What it does | Details |
|---|---|---|
| Sensor graph | 207 sensors; routing graph of 11,546 directed sensor-to-sensor distance pairs (forecast subgraph: 1,515) | `data/processed/graph_validation_report.md` |
| Model selection | Evaluates the four trained models (LSTM, T-GCN, T-GCN v2, MTGNN) on one protocol; MTGNN selected by validation MAE (2.7439 mph) | `results/`, `RECOVERY_REPORT.md` |
| Route advisor | NetworkX Dijkstra on travel time; baseline (last observed speeds) vs MTGNN forecast speeds | `PHASE4_ROUTE_ADVISOR.md` |
| Demo app | Streamlit app: pick sensors, horizon, graph and a historical window | `PHASE5_APP.md`, `figures/app/app_full_page.png` |

MTGNN test MAE: 2.690 / 3.052 / 3.491 mph at 15 / 30 / 60 min (RMSE 5.163 / 6.153 / 7.173).

## Run (from this folder)
```bash
pip install -r requirements.txt
python -m src.graph_builder      # first time only: downloads the raw METR-LA files into data/raw/ (gitignored)
streamlit run app.py             # the demo app
python -m src.demo_route         # command-line route comparison
python -m src.evaluate_models    # re-runs the model evaluation (about 10 min on CPU)
python -m pytest tests -q        # 221 tests (1 GPU test skipped without a GPU)
```

## Relation to `traffic_predictor/`
The models were trained by Student 2 in [`../traffic_predictor/`](../traffic_predictor/). `models/` holds byte-identical copies of the four
best-weight files (`lstm.pt`, `tgcn.pt`, `tgcn_v2.pt`, `mtgnn.pt`), so this folder runs on its own; nothing is retrained here.
`src/models.py` is the notebook's architecture code, and a test checks it still matches `../traffic_predictor/traffic_predictor.ipynb`.
Nothing in `traffic_predictor/` is changed by this folder.

## Limitations
Historical data only; sensor network, not roads (no GPS, no turn-by-turn, no street geometry); distance units (meters) inferred;
one speed per edge and one horizon per trip; the forecast graph has 13 disconnected parts. Route gains are examples: the five-window
survey in `PHASE4_ROUTE_ADVISOR.md` is preliminary and does not show that MTGNN always improves travel time.
