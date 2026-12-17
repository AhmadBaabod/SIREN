# SIREN · Smart Intersection Brain

**Smart Intersection Response & Emergency Navigation**: the CS4085 Deep Learning course project (Dr. Naila Marir,
Effat College of Engineering). A smart intersection that **hears and sees** an approaching emergency vehicle, gives it a
green light, **forecasts traffic** on the nearby roads and **suggests the clearest route**.

- **Live app (public demo):** https://ahmadbaabod.github.io/SIREN/website/
- **2-minute demo video:** https://ahmadbaabod.github.io/SIREN/website/video.html ([file](website/siren_demo.mp4))
- **Paper (IEEE format):** [report/SIREN_report.pdf](report/SIREN_report.pdf) · **Live demo notebook** (upload any video, see both models' accuracy): [Open in Colab](https://colab.research.google.com/github/AhmadBaabod/SIREN/blob/main/camera_fusion/live_demo.ipynb)

![SIREN live console: the camera and siren scores, the fused alert and the traffic light switching to priority](docs/demo.gif)

> **Simulated scenario.** The demo clips are still pictures with mixed-in sound, and the traffic data is recorded
> Los Angeles freeway data (METR-LA, 2012). The ambulance is placed at a chosen METR-LA sensor. This is not a live
> traffic service, GPS navigation or a real traffic light.

## Team and parts

Each part is a self-contained folder with its own notebook or code, data notes, results and README.

| Part | Folder | What it does | Status |
|---|---|---|---|
| 1 · Siren detector + event log (Omar) | [`detector/`](detector/), [`app/`](app/) | CNN on mel spectrograms: siren vs. road noise; Streamlit alert event log | Done · [README](detector/README.md) · [event log](app/README.md). The alert screen uses this model. |
| 2 · Camera + fusion (Osama Abutaha) | [`camera_fusion/`](camera_fusion/) | YOLOv8n emergency-vehicle detector, camera + siren fusion rule, alert screen, simulated traffic light, ONNX CPU speed | Done · [README](camera_fusion/README.md) · [notebook](camera_fusion/camera_fusion.ipynb) |
| 3 · Traffic predictor (Ahmad Baabod) | [`traffic_predictor/`](traffic_predictor/) | LSTM baseline, GCN + GRU (T-GCN), DCRNN-style T-GCN v2 and MTGNN on METR-LA; zero-shot test on PEMS-BAY | Done · [README](traffic_predictor/README.md) · [notebook](traffic_predictor/traffic_predictor.ipynb) · [report](traffic_predictor/REPORT.md) |
| 4 · Route advisor + website (AL-Baraa Mashaab) | [`smart_route_advisor/`](smart_route_advisor/), [`website/`](website/) | Model selection, NetworkX route advisor on MTGNN forecasts, Streamlit demo; the public website that joins all parts | Done · [route advisor](smart_route_advisor/README.md) · [website](website/README.md) |

## Results

One table per part, as the brief asks: the key paper's result, our baseline and our best model.

**Siren model** (accuracy, precision, recall, F1)

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Asif et al. 2022 (MLP, Large-scale Emergency Siren & Road Noise) | 0.97 | – | – | – |
| Part 1 CNN · own test split (Large-scale Emergency Siren & Road Noise; from Student 1's training run) | 0.9792 | 0.9642 | 0.9933 | 0.9785 |
| Part 1 CNN · sireNNet, all 1,675 clips (1,254 sirens, 421 traffic; new data) | 0.9690 | 0.9847 | 0.9737 | 0.9791 |
| Part 1 CNN · UrbanSound8K, all 8,732 street clips (929 sirens; out of domain) | 0.600 | 0.177 | 0.752 | 0.286 |
| Part 1 CNN · UrbanSound8K, balanced 929 sirens + 929 others (mean of 20) | 0.667 | 0.642 | 0.752 | 0.693 |
| Part 1 CNN · ESC-50 fold 5, all 400 clips (8 sirens; out of domain) | 0.468 | 0.036 | 1.000 | 0.070 |
| Part 1 CNN · ESC-50 fold 5, balanced 8 sirens + 8 others (mean of 50) | 0.740 | 0.668 | 1.000 | 0.798 |

The siren model scores F1 0.98 on sirens vs. traffic noise (its own test split and the new sireNNet dataset), but on real street recordings it finds 75% of the sirens and also flags 79% of car horns, 81% of dog barks
and 72% of street music (it was trained on sirens vs. road noise only). Only the own-test-split row is comparable with Asif et al.; the others are different datasets. ([details](detector/README.md)).

**Camera model** (YOLOv8n, 416 px)

| | Precision | Recall | F1 | mAP@0.5 |
|---|---|---|---|---|
| Noor et al. 2024 (YOLOv8, their 3,000 images) | 0.976 | 0.958 | 0.967 | – |
| **Ours · Roboflow v4 test** | **0.966** | 0.816 | 0.885 | 0.889 |
| Ours · Bahrain v6 (never trained on) | 0.594 | 0.351 | 0.441 | 0.380 |

Gap: precision is close to the paper's, but recall is lower. Noor et al. used different images (10 countries,
including Saudi ambulances). On the Bahrain set the model finds only about 35% of the emergency vehicles and misses
about 65%, so more varied training images are the main fix.

**Fusion** with Part 1's final siren model. Only **4 clips of 15 s: 2 with an ambulance, 2 without** (0.5 min of
video without an ambulance); alert = rule + "2 of the last 3" checks ([details](camera_fusion/README.md))

| Rule | Ambulance clips detected | False alarms (in 0.5 min) | False alarms / min | Time to alert |
|---|---|---|---|---|
| either (the brief's rule: camera ≥ 0.5 or siren ≥ 0.5) | 2 / 2 | 2 | 4.0 | 0.4 s |
| both (camera ≥ 0.7 and siren ≥ 0.7) | 0 / 2 | 0 | 0.0 | – |
| **smart** (siren ≥ 0.8, or 0.6·siren + 0.4·camera ≥ 0.6) | **2 / 2** | **1 (white van)** | **2.0** | **2.8 s** |

The earlier table (stand-in siren model) showed 0 false alarms and 3.8 s; that is replaced. Its "4.05 per minute" was
1 false alarm in one 14.8-s clip.

**Traffic forecast** (METR-LA test split, masked MAE / RMSE in mph)

| | 5 min | 15 min | 30 min |
|---|---|---|---|
| DCRNN paper (Li et al. 2018) | – | 2.77 / 5.38 | 3.15 / 6.45 |
| DCRNN official README | 2.18 | 2.67 | 3.08 |
| MTGNN paper (strongest reference) | – | 2.69 / 5.18 | 3.05 / 6.17 |
| LSTM baseline (ours, time only) | 2.40 / 4.24 | 3.01 / 5.90 | 3.62 / 7.26 |
| GCN + GRU, T-GCN (ours) | 2.95 / 5.03 | 3.45 / 6.34 | 4.02 / 7.61 |
| T-GCN v2, diffusion GCN + GRU (ours) | 2.25 / 3.88 | 2.74 / 5.29 | 3.16 / 6.45 |
| **MTGNN re-implementation (ours, best)** | 2.26 / 3.94 | **2.69 / 5.16** | **3.05 / 6.15** |

Gap: our MTGNN reaches the error the MTGNN paper reports and is better than DCRNN, but it is our own version and one
training run (the paper averages 10), and newer models are better, e.g. STAEformer (CIKM 2023): 2.65 / 2.97. The 5
seeds in `smart_route_advisor/results/mtgnn_noise_sensitivity.csv` only change MTGNN's prediction-time graph noise;
they are not 5 trained models. The plain T-GCN is behind the LSTM (it was still improving after 100 epochs); T-GCN v2 adds DCRNN's
diffusion convolution and reaches DCRNN's level. PEMS-BAY results are in the [traffic README](traffic_predictor/README.md).

**Route advisor** (NetworkX shortest travel time on the sensor graph)

When the MTGNN forecast chose a different route from the one picked on current speeds, it was faster under the
speeds recorded 15 minutes later in **174 of 272** changed routes, which is **34.8% of all 500** tested pairs. The
median gain is only 0.038 min (2.3 s), so the gain is small, and the test covers only 5 time windows ([details](smart_route_advisor/PHASE4_ROUTE_ADVISOR.md)).

**Whole app**

| Measure | Result |
|---|---|
| Time to alert (smart rule, 2 ambulance clips, from clip start) | 2.8 s |
| False alarms (smart rule, 2 clips without an ambulance = 0.5 min) | 1 (white van) = 2.0 per minute |
| Whole detector per check: camera + siren + fusion (2-core CPU, 3 runs) | 43–48 ms median, 21–23 checks/s (5 needed) |
| Camera only (YOLOv8n, ONNX Runtime, 2-core CPU) | 17.7 frames/s (Colab) |

## Brief checklist

| Requirement | Where |
|---|---|
| Live emergency panel: video upload, YOLOv8 boxes, siren bar, fused alert with time stamp | [website](https://ahmadbaabod.github.io/SIREN/website/#live) · `camera_fusion/app/alert_screen.py` |
| Traffic forecast map with 5 / 15 / 30 min | website live console (5 / 15 / 30 min buttons) and route planner |
| Route advisor on alert, highlighted on the map | website live console |
| Event log (time, each model's confidence, decision) | website live console · alert screen CSV |
| 4 demo test scenarios | `camera_fusion/demo/`, buttons in the live console |
| Simulated signal priority (state machine) | `camera_fusion/detector/camera.py` (`TrafficLight`), website |
| YOLOv8 exported to ONNX, FPS on CPU | `camera_fusion/models/emergency_yolov8n.onnx`, 17.7 FPS |
| Public demo link | GitHub Pages (above) instead of Hugging Face Spaces |
| Arabic / English | website language button |

## Run it

| Part | How |
|---|---|
| Website | `cd website` · `python -m http.server 8000` · open http://localhost:8000 |
| Camera alert screen | `cd camera_fusion` · `pip install -r requirements.txt` · `streamlit run app/alert_screen.py` (needs [ffmpeg](https://ffmpeg.org/download.html)) |
| Route advisor app | `cd smart_route_advisor` · `pip install -r requirements.txt` · `python -m src.graph_builder` (first time) · `streamlit run app.py` |
| Traffic notebook | [Open in Colab](https://colab.research.google.com/github/AhmadBaabod/SIREN/blob/main/traffic_predictor/traffic_predictor.ipynb), Runtime → Run all |
| Camera notebook | [Open in Colab](https://colab.research.google.com/github/AhmadBaabod/SIREN/blob/main/camera_fusion/camera_fusion.ipynb) with a T4 GPU and a Roboflow key (see its README) |

Datasets are not stored in git: `camera_fusion/data/README.md` and `traffic_predictor/data/README.md` list them and
the notebooks download them; `smart_route_advisor` downloads METR-LA with `python -m src.graph_builder`.

## Credits

**Code we built on**

- [nnzhan/MTGNN](https://github.com/nnzhan/MTGNN): MTGNN model, rebuilt in `traffic_predictor/`
- [lehaifeng/T-GCN](https://github.com/lehaifeng/T-GCN): T-GCN cell
- [liyaguang/DCRNN](https://github.com/liyaguang/DCRNN): METR-LA / PEMS-BAY data, road graph and data split; diffusion convolution in T-GCN v2
- [PyTorch Geometric Temporal](https://github.com/benedekrozemberczki/pytorch_geometric_temporal): METR-LA loader
- [Ultralytics](https://github.com/ultralytics/ultralytics): YOLOv8n training and ONNX export
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (Python and Web): CPU and in-browser inference
- [NetworkX](https://github.com/networkx/networkx): route search · [Streamlit](https://github.com/streamlit/streamlit): Python apps · [librosa](https://github.com/librosa/librosa): mel spectrograms

**Data:** METR-LA and PEMS-BAY (DCRNN) · Roboflow Emergency Vehicle Detection v4 · University of Bahrain Emergency
Vehicles Det v6 (CC BY 4.0) · Open Images V7 (vans, trucks and buses as look-alikes) · ESC-50 (CC BY-NC 3.0).

**Papers:** Li et al., DCRNN, ICLR 2018 · Wu et al., MTGNN, KDD 2020 · Zhao et al., T-GCN, IEEE T-ITS 2020 · Noor et al.,
Applied Sciences 2024 · Asif et al., Scientific Data 2022 · Mecocci & Grassi, RTAIAED, 2024.
