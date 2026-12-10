# Camera model + fusion (Student 2)

Detects an emergency vehicle in camera frames with **YOLOv8n**, joins that score with a **siren** score into one
alert (**fusion**), and drives the **live alert screen** and a **traffic-light simulation**. This folder covers
Student 2's steps 1–17 in the 4-student SIREN plan: camera model, fusion, the 4 demo cases, and the app panel.

Everything for this part stays in this folder.

```
camera_fusion/
  camera_fusion.ipynb      the one notebook, run top to bottom (Colab, T4 GPU), with the outputs of the full run:
                             1 setup · 2 data · 3 YOLOv8n training · 4 testing · 5 ONNX + CPU speed
                             6 stand-in siren model · 7 fusion rules · 8 the 4 demo cases · 9 traffic light + videos
                             10 hand-over files + results summary
  detector/camera.py       detect_frame(), detect_boxes() + draw_boxes() (score and boxes from one model run), fuse(), AlertSmoother ("2 of the last 3"), TrafficLight, make_alert_event()
  detector/audio_siren_esc50.py   stand-in score_audio(window) until Student 1's siren model is merged
  app/alert_screen.py      Streamlit live alert screen (video + boxes, two confidence bars, alert, traffic light, log)
  models/                  emergency_yolov8n.pt / .onnx (camera), siren_cnn_esc50.pt (stand-in siren model)
  results/                 all result tables (CSV/JSON) written by the notebook, YOLO training log and settings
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
from detector.audio_siren_esc50 import score_audio   # replace with Student 1's detector/audio.py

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

### Stand-in siren model (CNN on log-mel spectrograms, ESC-50, tested on fold 5)

| Test | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Clean (8 sirens among 400 sounds) | 0.920 | 0.184 | 0.875 | 0.304 |
| Noisy (sirens mixed with other sounds, balanced) | 0.888 | 0.928 | 0.840 | 0.882 |

It finds 7 of 8 clean sirens but also flags other loud sounds, so it is only a stand-in until Student 1's model is merged.

### Fusion on the 4 demo cases (alert = rule + "2 of the last 3")

| Rule | Missed alerts | False alarms / min (all clips) | Mean time to alert |
|---|---|---|---|
| either (camera ≥ 0.5 or siren ≥ 0.5) | 0 | 4.05 (white van) | 2.1 s (incl. the van's false alarm) |
| both (camera ≥ 0.7 and siren ≥ 0.7) | 2 (cases 1 and 2) | 0 | – |
| **smart** (siren ≥ 0.8, or 0.6·siren + 0.4·camera ≥ 0.6) | **0** | **0** | 3.8 s |

The notebook chose **smart**. In case 4 the camera scores the white van about 0.8 for 3 s
(`figures/demo_signals.png`); the siren stays low, so smart gives no alert while *either* gives a false alarm.

## What to know

- **Domain shift.** On Bahrain the camera misses most ambulances (recall 0.35). In demo case 1, built from Bahrain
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
- **Student 1 (siren model, event log):** save `score_audio(window)` (3 s, mono, 22,050 Hz → 0–1) as
  `detector/audio.py`, either in a top-level `detector/` part folder or in `camera_fusion/detector/`; the alert
  screen finds it in either place, uses it instead of the stand-in and names the active siren model in the sidebar. Re-run notebook part 8 with it to update
  the fusion table.

## References

Noor et al., *A Cloud-Based Ambulance Detection System Using YOLOv8*, Applied Sciences 2024 ·
Mecocci & Grassi, *RTAIAED: A Real-Time Ambulance in an Emergency Detector*, 2024 ·
Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM MM 2015 · Ultralytics YOLOv8.
