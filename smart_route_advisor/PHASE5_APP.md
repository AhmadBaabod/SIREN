# Phase 5: Application Integration and Interactive Demo

> **SIREN is currently a sensor-network demonstration using historical METR-LA data. It is not a live traffic service or real GPS navigation system.**
> The app shows this notice at the top of every page, including its error screens.

## What it does
A local Streamlit app (`app.py`) that lets you pick two sensors, a historical window, a horizon and a graph, then shows the MTGNN forecast,
the recommended sensor path and a baseline vs MTGNN comparison. Nothing is deployed, nothing is downloaded at run time, no model is trained.

## Architecture
```
app.py                  UI only (Streamlit): widgets, layout, caching decorators, error display
src/app_logic.py        glue without UI: environment checks, history/window handling, ForecastCache, comparison tables
src/app_plots.py        Matplotlib figures (forecast, travel times, sensor map)
--- existing, imported and not modified ---
src/forecasting.py      predict_traffic (MTGNN by default)         Phase 3
src/route_advisor.py    recommend_route (NetworkX Dijkstra)         Phase 4
src/data_loader.py      historical METR-LA                          Phase 3
```
`app_logic` contains no model loading, forecasting or routing algorithm. `tests/test_app.py` also checks that the UI files do not
contain routing or model-loading code.

## How forecasting and routing are integrated
1. The window (12 recorded readings, oldest first) is cut from the historical METR-LA recording.
2. `ForecastCache.get` calls `predict_traffic(window, last_timestamp)` once and keeps the full `(12, 207)` forecast (+5 ... +60 min).
   The model is loaded once inside `predict_traffic` (default `mtgnn`, selected on validation in Phase 3, unchanged).
3. `recommend_route(origin, destination, window, last_timestamp, horizon, graph=...)` is called with that forecast supplied through its
   `forecaster` hook, so choosing another origin, destination, horizon or graph reuses the forecast and never reruns the model.
   The baseline (last observed row) and MTGNN routes, the comparison and the invalid-speed handling are exactly Phase 4's.

## Caching (no stale predictions)
The forecast cache key is (model, window end time, hash of the window values). A different window, time or model can never receive an
older forecast; the horizon is deliberately not part of the key because one inference covers all horizons. Returning to an earlier
window is answered from the cache. The history and sensor table are loaded once per server process (`st.cache_resource`). A failed
inference is not cached. Tests count the real inference calls.

## Interface
Sidebar: origin and destination (only the 207 ids of `sensors.csv`), horizon 15 / 30 / 60 min, graph (forecast or all-pairs),
window end date and time (5-minute grid within 2012-03-01 00:55 ... 2012-06-27 23:55). The default is 2012-06-18 17:00
(a weekday rush hour in the Phase 3 test split). Main page:
1. **Historical window**: the selected timestamp, its Phase 3 split (a `train` window is flagged as in-sample) and how many sensors have no reading.
2. **MTGNN forecast**: horizon, mean predicted speed, sensors with unusable predicted speeds (listed, never replaced), a chart of the recorded
   hour plus the forecast for chosen sensors, and a table of all 207 predicted speeds.
3. **Route recommendation**: sensor path, hops, distance, time, edge table, excluded edges and invalid sensors; a clear explanation if there is no route.
4. **Baseline vs MTGNN**: route changed yes/no, and two comparisons kept apart:
   * (1) each route with its own speed source (baseline route with observed speeds, MTGNN route with predicted speeds): different information, not a clean quality measure;
   * (2) both routes under the same MTGNN forecast: the fairer comparison, still a forecast-based estimate.
   A look-back (speeds actually recorded later, history only) is available in an expander.
5. **Sensor map**: sensor locations only, drawn as markers numbered in visiting order. No roads, no connecting lines.

## Error handling
Readable messages, never a traceback, and no invented values: missing packages, missing files (sensors, edges, weights, history),
invalid or off-grid or out-of-range timestamps, model load/run failures, a forecast of the wrong shape, unusable predicted speeds
(excluded and listed), same origin and destination, unknown sensor ids, and no available route (with a hint to try the all-pairs graph).

## Install and launch
```
cd smart_route_advisor
pip install -r requirements.txt          # torch, networkx, pandas, matplotlib, streamlit, pytest, ...
streamlit run app.py                     # opens http://localhost:8501
```
The data (`data/raw/METR-LA.zip`) must exist: run `python -m src.graph_builder` once if it does not (the app itself never downloads). Trained
weights are in `models/`.
Tests: `python -m pytest tests -q` (includes Phase 2, 3, 4 tests and the app tests; app tests mock inference except a few that use the real model).

## Known limitations
* Historical recording only: no live traffic and no live feed. The timestamp shown is the recorded time of the window.
* Sensor network, not a road network: no GPS, no turn-by-turn, no street geometry; trips start and end at sensors. The map shows sensor locations only.
* All Phase 4 limitations apply (distance units inferred, one speed per edge, one horizon per trip, forecast graph disconnected in 13 parts).
* A single route change or time gain is one example; it does not show that MTGNN always improves travel time. The five-window survey in
  `PHASE4_ROUTE_ADVISOR.md` is preliminary.
* Windows in the training part of the recording are in-sample for the model (flagged in the app).
* The app runs on CPU; the first forecast of a new window takes a moment, repeated selections are instant.
* A fresh page load shows Streamlit's "Deploy" menu; nothing is deployed by this project.
