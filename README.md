# SIREN
Smart Intersection Response & Emergency Navigation: the CS4085 Deep Learning project "Smart Intersection Brain".

Each part lives in its own folder with its own notebooks, data and README.

| Folder | Part | Status |
|---|---|---|
| [`traffic_predictor/`](traffic_predictor/) | Student 3: traffic speed forecasting on METR-LA (LSTM, GCN + GRU) | LSTM, GCN + GRU (T-GCN and v2) and MTGNN trained; MTGNN matches its paper (MAE 2.69 / 3.05 at 15 / 30 min), T-GCN v2 matches DCRNN; LSTM also tested on PEMS-BAY without retraining. [Report](traffic_predictor/REPORT.md) |
| [`camera_fusion/`](camera_fusion/) | Emergency vehicle camera model (YOLOv8n) + camera/siren fusion, live alert screen and traffic-light simulation (Student 2, Osama) | Done. YOLOv8n: v4 test P 0.966 / R 0.816 / mAP@0.5 0.889; Bahrain (never trained on) mAP@0.5 0.380 fair / 0.246 strict; 17.7 FPS on CPU (ONNX). "Smart" fusion rule: 0 missed alerts and 0 false alarms on the 4 demo cases. Uses a stand-in siren model until Student 1's is merged. [README](camera_fusion/README.md) |
| [`smart_route_advisor/`](smart_route_advisor/) | Student 4: model selection, Sensor-Network Smart Route Advisor (NetworkX + MTGNN forecasts) and a Streamlit demo app | Done: MTGNN selected (val MAE 2.744); baseline vs MTGNN routing; app runs locally on historical METR-LA. Not GPS navigation. [README](smart_route_advisor/README.md) |
| [`website/`](website/) | Student 4: project website: live intersection console (detection, alert, simulated light, event log, route on alert), route planner map, forecast explorer, results, team, demo video; Arabic / English | Done. Live: https://ahmadbaabod.github.io/SIREN/website/ (after GitHub Pages is turned on, see [README](website/README.md)). [Demo video](https://ahmadbaabod.github.io/SIREN/website/video.html) |
| _more parts coming_ | Siren model, … | Not started |
