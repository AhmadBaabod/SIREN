# SIREN
Smart Intersection Response & Emergency Navigation: the CS4085 Deep Learning project "Smart Intersection Brain".

Each part lives in its own folder with its own notebooks, data and README.

| Folder | Part | Status |
|---|---|---|
| [`traffic_predictor/`](traffic_predictor/) | Student 2: traffic speed forecasting on METR-LA (LSTM, GCN + GRU) | LSTM, GCN + GRU (T-GCN and v2) and MTGNN trained; MTGNN matches its paper (MAE 2.69 / 3.05 at 15 / 30 min), T-GCN v2 matches DCRNN; LSTM also tested on PEMS-BAY without retraining. [Report](traffic_predictor/REPORT.md) |
| [`smart_route_advisor/`](smart_route_advisor/) | Student 4: model selection, Sensor-Network Smart Route Advisor (NetworkX + MTGNN forecasts) and a Streamlit demo app | Done: MTGNN selected (val MAE 2.744); baseline vs MTGNN routing; app runs locally on historical METR-LA. Not GPS navigation. [README](smart_route_advisor/README.md) |
| _more parts coming_ | Emergency detector, app, … | Not started |
