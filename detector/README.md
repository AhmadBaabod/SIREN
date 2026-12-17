# Part 1 · Siren detector (Student 1, Omar Abdulkarim)

A small CNN that hears a siren. Input: 3 s of mono audio at 22,050 Hz. It turns the window into a
128-band log-mel spectrogram, normalises it with `models/norm.json`, and returns the siren confidence (0–1).

| File | What it is |
|---|---|
| `audio_model.py` | `SirenCNN` (4 conv blocks 16→32→64→128, global average pool, 1 output) and `score_audio(window)` |
| `audio.py` | the name the alert screen looks for; it re-exports `score_audio` from `audio_model.py` |
| `models/siren_cnn.pt` | trained weights (state dict) |
| `models/norm.json` | spectrogram mean / std used in training |

```python
from detector.audio_model import score_audio
p = score_audio(window)   # window: 1-D numpy array, mono, 22,050 Hz, about 3 s
```

Data: Large-scale Emergency Siren & Road Noise dataset (see the project plan).

## Out-of-domain test (ESC-50 fold 5)

400 everyday sounds the model never saw (8 sirens); the middle 3 s of each clip is scored, threshold 0.5.
Measured on Colab on 2026-12-16 with [`camera_fusion/live_demo.ipynb`](../camera_fusion/live_demo.ipynb), section 4.

| Test | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| All 400 clips (8 sirens) | 0.468 | 0.036 | 1.000 | 0.070 |
| Balanced: 8 sirens + 8 random others (mean of 50 draws) | 0.740 | 0.668 | 1.000 | 0.798 |

It finds all 8 sirens but also flags 213 of the 392 other sounds (confusion matrix: 179 correct "not siren",
213 false "siren", 0 missed sirens, 8 found). Clock alarms, hens, roosters, crying babies, dogs and tooth brushing
score higher on average than sirens: the model was trained on sirens vs. road noise only, so most loud tonal
sounds look like sirens to it. The in-domain test numbers (Large-scale Emergency Siren & Road Noise test split)
are to be added by Student 1.

## Fusion with the camera (4 demo clips)

Run with `camera_fusion/tools/fusion_final_siren.py` (results in `camera_fusion/results/final_siren/`):

| Clip | Mean siren score |
|---|---|
| 1 seen and heard | 0.72 |
| 2 heard, ambulance hidden | 0.68 |
| 3 normal traffic | 0.19 |
| 4 white van (look-alike) | 0.19 |

Smart rule: both ambulance clips detected, **2.8 s** after the start of the clip; **1 false alarm** (white van)
in 0.5 minutes of video without an ambulance (2.0 per minute). An earlier version of this README said "2.2 s mean
time to alert": that average wrongly included the van's false alarm and is corrected here.

The alert screen (`camera_fusion/app/alert_screen.py`) and the website use this model.
