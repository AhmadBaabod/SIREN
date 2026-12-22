# Part 1 · Siren detector (Student 1, Omar Abdulkarim)

A small CNN that hears a siren. Input: 3 s of mono audio at 22,050 Hz. It turns the window into a
128-band log-mel spectrogram, normalises it with `models/norm.json`, and returns the siren confidence (0–1).

| File | What it is |
|---|---|
| `audio_model.py` | `SirenCNN` (4 conv blocks 16→32→64→128, global average pool, 1 output) and `score_audio(window)` |
| `audio.py` | the name the alert screen looks for; it re-exports `score_audio` from `audio_model.py` |
| `models/siren_cnn.pt` | v1 trained weights (state dict, Omar) |
| `models/siren_cnn_v2.pt` | **v2** weights: same network, retrained with horns, dogs, music, children and other street sounds as "not siren" (see [`camera_fusion/v2/`](../camera_fusion/v2/README.md)). `audio_model.py` loads v2 when it is present; set `SIREN_AUDIO_WEIGHTS=siren_cnn.pt` for v1 |
| `models/norm.json` | spectrogram mean / std used in training |

```python
from detector.audio_model import score_audio
p = score_audio(window)   # window: 1-D numpy array, mono, 22,050 Hz, about 3 s
```

Data: Large-scale Emergency Siren & Road Noise dataset (see the project plan).

## v2 (retrained after Dr. Marir's review)

Held-out test, threshold 0.5. UrbanSound8K fold 10 and 15% of the siren dataset were never used in training.

| Test | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| UrbanSound8K fold 10 (837 clips, 83 sirens) | v1 | 0.583 | 0.154 | 0.711 | 0.253 | 0.722 |
| | **v2** | **0.925** | **0.598** | **0.735** | **0.659** | **0.950** |
| Siren dataset, our test 15% (276 files) | v1* | 0.967 | 0.956 | 0.978 | 0.967 | 0.990 |
| | v2 | 0.946 | 0.934 | 0.955 | 0.945 | 0.987 |

| ESC-50, all 2,000 clips (40 sirens), never used by either model | v1 | 0.467 | 0.035 | 0.975 | 0.068 | 0.843 |
| | v2 | 0.976 | 0.431 | 0.700 | 0.533 | 0.903 |

\* v1 may have trained on some of these files (Omar's split is not known).

v2 is stricter: it hears 28 of the 40 ESC-50 sirens (v1: 39). On the 4 old demo clips, where a siren is mixed with a
loud engine, it stays below 0.27 (v1: 0.99).

Called "siren" by v1 → v2 on fold 10:
- car horn 76% → 0%;
- dog bark 83% → 1%;
- street music 77% → 3%;
- children playing 64% → 3%;
- engine idling 17% → **33%** (worse).

## In-domain and new-data tests (Student 1, Colab)

| Test | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Own test split, Large-scale Emergency Siren & Road Noise (from the training run) | 0.9792 | 0.9642 | 0.9933 | 0.9785 |
| sireNNet (Shah & Singh 2023, doi 10.17632/j4ydzzv4kb.1), all 1,675 clips: 1,254 sirens, 421 traffic | 0.9690 | 0.9847 | 0.9737 | 0.9791 |
| UrbanSound8K, mean of the 10 official folds | 0.5958 | 0.1724 | 0.7356 | 0.2760 |

Both high scores are sirens vs. traffic noise only, the two classes the model was trained on.
Saved by Student 1 as `siren_models/comparison_table.csv` in his Drive.

## Test on real street sounds (UrbanSound8K)

All 8,732 UrbanSound8K clips (929 sirens), never seen in training; middle 3 s of each clip, threshold 0.5.
Run with `tools/eval_urbansound8k.py` on Colab (2026-12-17); full results in `results/urbansound8k_final_siren.json`.

| Test | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| All 8,732 clips (929 sirens) | 0.600 | 0.177 | 0.752 | 0.286 |
| Balanced: 929 sirens + 929 random others (mean of 20 draws) | 0.667 | 0.642 | 0.752 | 0.693 |

ROC-AUC 0.766. Share of each class flagged as siren: siren 75%, dog bark 81%, car horn 79%, street music 72%,
children playing 68%, gun shot 26%, drilling 19%, jackhammer 19%, air conditioner 14%, engine idling 9%.
The model finds most real sirens but confuses horns, dogs and music with sirens: it should be retrained with these
sounds as negatives.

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
sounds look like sirens to it. See the in-domain and sireNNet results above.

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
