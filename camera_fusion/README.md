# Camera model + fusion (Student 2)

Detects an emergency vehicle in camera frames with **YOLOv8n**, joins that score with a **siren** score into one
alert (**fusion**), and drives the **live alert screen** and a **traffic-light simulation**. This folder covers
Student 2's steps 1–17 in the 4-student SIREN plan: camera model, fusion, the 4 demo cases, and the app panel.

Everything for this part stays in this folder.

> **v2 (22 Dec 2026, after Dr. Marir's review):** retrained camera (Bahrain + white vans) and siren models, **rule v2**
> (3-s warm-up, longer siren when the camera sees nothing, never camera alone) and a **one-time test on 40 new clips**:
> fusion 17/20 ambulances caught, 0.94 false alarms/min; siren only 18/20, 1.41/min; camera only 15/20, 0/min.
> See [`v2/README.md`](v2/README.md). The app (`detector/camera.py`, `app/alert_screen.py`) now uses the v2 models
> when present and rule v2 by default; the v1 results below are kept as the earlier version.

```
camera_fusion/
  camera_fusion.ipynb      the one notebook, run top to bottom (Colab, T4 GPU), with the outputs of the full run:
                             1 setup · 2 data · 3 YOLOv8n training · 4 testing · 5 ONNX + CPU speed
                             6 stand-in siren model · 7 fusion rules · 8 the 4 demo cases · 9 traffic light + videos
                             10 hand-over files + results summary
  detector/camera.py       detect_frame(), detect_boxes() + draw_boxes() (score and boxes from one model run), fuse(), AlertSmoother ("2 of the last 3"), TrafficLight, make_alert_event()
  detector/audio_siren_esc50.py   the earlier stand-in score_audio(window); the alert screen now uses Student 1's model (../detector/audio.py)
  app/alert_screen.py      Streamlit live alert screen (video + boxes, two confidence bars, alert, traffic light, log)
  models/                  emergency_yolov8n.pt / .onnx (camera), siren_cnn_esc50.pt (stand-in siren model)
  results/                 all result tables (CSV/JSON) written by the notebook, YOLO training log and settings
  results/final_siren/     fusion and timing with Student 1's final siren model (the numbers in the paper)
  tools/                   fusion_final_siren.py, time_full_system.py: re-create results/final_siren/ on a CPU
  figures/                 plots for the report and slides
  demo/                    the 4 annotated demo videos (15 s each, with sound)
  data/README.md           datasets, links and licences (datasets are not stored in git)
  requirements.txt
```

## Run

**Notebook:** open
[the notebook in Colab](https://colab.research.google.com/github/AhmadBaabod/SIREN/blob/main/camera_fusion/camera_fusion.ipynb),
choose **Runtime → Change runtime type → T4 GPU**, add your Roboflow key to Colab Secrets as `ROBOFLOW_API_KEY`,
then **Runtime → Run all** twice: the first run installs packages and restarts. Data and results are kept in
`MyDrive/SIREN_student2/`, so after a disconnect run all again: finished steps are skipped and YOLO training resumes.
The full run took about 45 min on a T4 (downloads ≈ 15 min, 31 training epochs at about 35 s each, the rest testing and videos).

**Alert screen** (needs [ffmpeg](https://ffmpeg.org/download.html) on the PATH to read the video's sound; without it the app warns and scores the camera only):

```bash
cd camera_fusion
pip install -r requirements.txt
streamlit run app/alert_screen.py
```

Upload one of the videos in `demo/` (or any junction video with sound) and press **▶ Play**.

**In other code** (for the team app):

```python
from detector.camera import detect_frame, fuse, AlertSmoother, TrafficLight, make_alert_event
# siren model: Student 1's ../detector/audio.py (load it by file path, as app/alert_screen.py does)

cam = detect_frame(frame)               # BGR frame → highest emergency-vehicle score, 0–1
siren = score_audio(last_3_seconds)     # mono 22,050 Hz audio → siren probability, 0–1
alert = smoother.update(fuse(cam, siren, "smart"))
```

## Results (full run, Colab T4, 2026-12-05)

### Camera model (YOLOv8n, 416 px, 31 epochs, early stopping)

The Roboflow v4 dataset labels all emergency vehicles (ambulance, police, fire truck) as one class, `emergency`,
so the model detects **emergency vehicles**, not only ambulances. Bahrain is scored two ways: *fair* (ambulance and
fire-truck boxes count as correct, the same meaning as our class) and *strict* (ambulances only).

| Model / test set | Precision | Recall | F1 | mAP@0.5 |
|---|---|---|---|---|
| Noor et al. 2024 (YOLOv8, different images) | 0.976 | 0.958 | 0.967 | – |
| Ours · Roboflow v4 test (147 images) | 0.966 | 0.816 | 0.885 | 0.889 |
| Ours · Bahrain v6, fair (1,675 images, never trained on) | 0.594 | 0.351 | 0.441 | 0.380 |
| Ours · Bahrain v6, strict | 0.336 | 0.345 | 0.341 | 0.246 |

- Wrong boxes on Bahrain at confidence 0.5: 0.017 per image (fair), 0.070 per image (strict).
- Held-out vans, trucks and buses (Open Images, not used in training) wrongly flagged: 4 of 194 (2.1%).
- Speed with ONNX Runtime on a 2-core CPU: **17.7 FPS** (target ≥ 10).

### Fusion with Student 1's final siren model (the numbers in the paper)

Re-run on CPU on 2026-12-17 with `tools/fusion_final_siren.py` (results in `results/final_siren/`). Thresholds unchanged.
4 clips of 15 s: 2 with an ambulance, 2 without (0.5 min of video without an ambulance). Checks every 0.2 s.

| Rule | Ambulance clips detected | False alarms (in 0.5 min) | False alarms / min | Time to alert |
|---|---|---|---|---|
| either (camera ≥ 0.5 or siren ≥ 0.5) | 2 / 2 | 2 (normal traffic, white van) | 4.0 | 0.4 s |
| both (camera ≥ 0.7 and siren ≥ 0.7) | 0 / 2 | 0 | 0.0 | – |
| **smart** (siren ≥ 0.8, or 0.6·siren + 0.4·camera ≥ 0.6) | **2 / 2** | **1 (white van, 0.4–2.0 s)** | **2.0** | **2.8 s** |

- *Time to alert* = time of the first alert from the start of the clip (the siren sounds from the start), averaged
  over the two ambulance clips only. *False alarms / min* = alerts that switch on in the 2 clips without an
  ambulance ÷ their 0.5 minutes.
- The van false alarm happens while the audio window is still shorter than 3 s (siren score ≈ 0.5) and the camera
  scores the van ≈ 0.8 (`figures/demo_signals_final.png`).
- Whole detector on a 2-core CPU (camera + siren + fusion, `tools/time_full_system.py`, 3 runs × 300 checks):
  median **43–48 ms per check** (95th percentile 59–61 ms), i.e. 21–23 checks/s; the system needs 5 checks/s.

### Stand-in siren model (earlier version; CNN on log-mel spectrograms, ESC-50, tested on fold 5)

| Test | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Clean (8 sirens among 400 sounds) | 0.920 | 0.184 | 0.875 | 0.304 |
| Noisy (sirens mixed with other sounds, balanced) | 0.888 | 0.928 | 0.840 | 0.882 |

It finds 7 of 8 clean sirens but also flags other loud sounds. It was a stand-in until Student 1's model was merged and is no longer used.

### Fusion on the 4 demo cases with the stand-in siren model (earlier version, replaced by the table above)

| Rule | Missed alerts | False alarms / min (as computed then) | Mean time to alert (as computed then) |
|---|---|---|---|
| either (camera ≥ 0.5 or siren ≥ 0.5) | 0 | 4.05 (white van) | 2.1 s (incl. the van's false alarm) |
| both (camera ≥ 0.7 and siren ≥ 0.7) | 2 (cases 1 and 2) | 0 | – |
| **smart** (siren ≥ 0.8, or 0.6·siren + 0.4·camera ≥ 0.6) | **0** | **0** | 3.8 s |

The notebook chose **smart**. With the stand-in the siren stayed low on the white van, so smart gave no alert.
Two definitions in that table were misleading and are fixed in the table above: 4.05 / min is **1 false alarm in one
14.8-s clip** (1 ÷ 0.247 min), and the *either* mean time to alert also averaged in the van's false-alarm time.

## What to know

- **Domain shift.** On Bahrain the camera finds only about 35% of the emergency vehicles and misses about 65% (recall 0.35). In demo case 1, built from Bahrain
  ambulance pictures, the camera score stays below 0.3 and the alert comes from the siren. Training on more varied
  ambulance images (e.g. Gulf ambulances) is the main improvement left.
- **Simulated scenario.** The demo clips are still pictures with a slow zoom plus mixed ESC-50 sounds, built only
  from data the models never trained on (Bahrain images, held-out Open Images, ESC-50 fold 5). The app shows a
  permanent "Simulated scenario" banner.
- **Not a head-to-head comparison** with Noor et al.: they used other images (10 countries, incl. Saudi ambulances).

## Hand-over

- **App (team):** `detector/camera.py` + `models/` + `app/alert_screen.py`. The alert event fields are
  `time`, `camera_confidence`, `siren_confidence`, `decision`, `rule`; rename them in `make_alert_event` if the team
  contract uses other names.
- **Student 1 (siren model, event log):** done. Student 1's `score_audio(window)` is in the top-level `detector/`
  folder (`detector/audio.py`); the alert screen loads it automatically and names it in the sidebar. The fusion
  table with it is above (`tools/fusion_final_siren.py`).

## References

Noor et al., *A Cloud-Based Ambulance Detection System Using YOLOv8*, Applied Sciences 2024 ·
Mecocci & Grassi, *RTAIAED: A Real-Time Ambulance in an Emergency Detector*, 2024 ·
Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM MM 2015 · Ultralytics YOLOv8.
