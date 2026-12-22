# SIREN v2 · retrained models, rule v2, 40 new clips, one-time test

This answers Dr. Marir's review of 22 Dec 2026. On the first 4 demo clips the siren alone did better than the fusion,
because the camera caused a false alarm on a white van. She asked for six changes. All six are in
[`SIREN_v2_retrain_and_test.ipynb`](SIREN_v2_retrain_and_test.ipynb), run in Colab: siren and camera training on a T4 GPU,
the rest on CPU. The saved notebook is the final CPU run, and its outputs are in this folder.

| # | Asked | Done |
|---|---|---|
| 1 | Wait for the full 3 s of sound before the first decision | No decision before t = 3 s (all systems in the test) |
| 2 | Retrain the siren model with horns, dogs, music, children as "not siren"; keep files only for the test | Siren v2 (Part 2) |
| 3 | Retrain the camera with Gulf ambulances, and white vans as "not ambulance" | Camera v2 (Part 3) |
| 4 | Siren heard but camera sees nothing → ask for a longer siren | Rule v2 (Part 5) |
| 5 | About 40 new clips, half with an ambulance, with hard cases | 40 test clips (Part 6, `clips/test/`) |
| 6 | Fix the rule first, then test one time: siren only, camera only, fusion | `results/rule_v2_frozen.json`, then `results/test_once_v2.csv` |

## What is held out

Never used for training or for choosing the rule:
- UrbanSound8K fold 10;
- the test part of the siren dataset (15%, by file, seed 42);
- the Bahrain test split (103 pictures);
- 63 white vans from the Open Images *test* split;
- the Roboflow v4 test split.

The one free number of the rule was chosen on 12 dev clips made only from validation data (UrbanSound8K fold 9, Bahrain
validation, v4 validation, the v1 look-alike set).

## Siren model v2

Same network and input as Omar's v1, started from his weights. It was trained for 25 epochs and the best dev F1 was kept
(0.952, epoch 17).
- **Siren:** the siren-dataset sirens of the train split and the UrbanSound8K sirens of folds 1–8.
- **Not siren:** road noise and every other UrbanSound8K sound of folds 1–8.
- **Mixing:** half of the sirens are mixed with a horn, music, dog or child sound, so a siren under a horn still counts
  as a siren.

| Test (held out) | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| UrbanSound8K fold 10 (837 clips, 83 sirens) | v1 (Omar) | 0.583 | 0.154 | 0.711 | 0.253 | 0.722 |
| | **v2** | **0.925** | **0.598** | **0.735** | **0.659** | **0.950** |
| Siren dataset, test part (276 files, 134 sirens) | v1* | 0.967 | 0.956 | 0.978 | 0.967 | 0.990 |
| | v2 | 0.946 | 0.934 | 0.955 | 0.945 | 0.987 |

| ESC-50, all 2,000 clips (40 sirens), never used by either model | v1 | 0.467 | 0.035 | 0.975 | 0.068 | 0.843 |
| | v2 | 0.976 | 0.431 | 0.700 | 0.533 | 0.903 |

\* v1 was trained on this dataset with Omar's own split, which we do not know, so this v1 row may include files it trained on.

ESC-50 (`results/esc50_all_siren_v1_v2.json`) was run after the one-time test, as an extra check on a third dataset.
It shows the cost of v2:
- v2 hears **28 of 40** ESC-50 sirens; v1 heard 39.
- v2 flags very few other sounds (precision 0.43 vs 0.035).

On the four original demo clips, where an ESC-50 siren is mixed with a loud ESC-50 engine, siren v2 never goes above
0.27, while v1 reached 0.99 (`results/demo_clips_siren_v1_v2.json`). Rule v2 therefore raises no alert on those two
ambulance clips. v2 seems to have learned that a siren under a loud engine is engine noise. The website now shows
4 clips from the 40-clip test instead (clip 02 of four kinds).

Share of each fold-10 class called "siren" (threshold 0.5), v1 → v2:
- car horn 76% → **0%**;
- dog bark 83% → 1%;
- street music 77% → 3%;
- children playing 64% → 3%;
- **engine idling 17% → 33%** (worse);
- sirens 71% → 74%.

## Camera v2

YOLOv8n, same recipe as v1 (416 px, 80 epochs, batch 32, seed 42). Best validation mAP@0.5 was 0.970 at epoch 59.
- **Training images:** Roboflow v4 train, the Bahrain train split (1,382 pictures, all classes → "emergency vehicle"), the 298
  v1 vans, trucks and buses, and 18 white vans from Open Images *validation* (pictures with an empty label).
- **Not in training:** none of the v1 look-alike test pictures.
- **Dataset:** 4,860 / 491 / 250 pictures for train / val / test.

| Test (held out) | v1 | v2 |
|---|---|---|
| Roboflow v4 test: P / R / F1 / mAP@0.5 | 0.966 / 0.816 / 0.885 / 0.889 | 0.989 / 0.860 / 0.920 / 0.920 |
| Bahrain test, all emergency vehicles | 0.585 / 0.292 / 0.389 / 0.338 | **0.984 / 0.951 / 0.967 / 0.976** |
| Bahrain test, ambulance class only | 0.288 / 0.281 / 0.285 / 0.196 | 0.495 / **0.931** / 0.646 / 0.578 |
| White vans, Open Images test: pictures flagged | 1 / 63 | **0 / 63** |
| v1 look-alikes (vans, trucks, buses): flagged | 2 / 194 | 4 / 194 |

These Bahrain numbers use only the 103 test-split pictures. The earlier report tested v1 on all Bahrain pictures
(recall 0.351), so the two are not the same test.

## Rule v2 (frozen before the test)

Checks every 0.2 s, alert when 2 of the last 3 checks say yes:
- **Warm-up:** no decision until t ≥ 3 s, when the microphone has a full 3 s of sound.
- **Seen and heard:** siren ≥ 0.5 **and** camera ≥ 0.5.
- **Heard only:** if the camera sees nothing, the siren must stay ≥ 0.8 for **1 s** in a row.
- The camera alone never raises an alert.

The thresholds 0.5 and 0.8 are kept from v1. The only free number, the 1 s, was chosen on the 12 dev clips. All three
choices (1, 2, 3 s) caught 6/6 dev ambulances with 0 false alarms, so the smallest was taken
(`results/rule_v2_dev_choice.csv`). The rule and the hashes of both model files were written to
`results/rule_v2_frozen.json` before any test clip existed. In the app this is `FusionV2` in `detector/camera.py`, the
default rule.

## The 40 test clips

Each clip is 15 s, five still pictures of 3 s each, with traffic sound (engine idling + air conditioner) underneath.
- **Ambulance clips:** the ambulance and siren start at 3 s or 6 s (the onset), and time to alert is measured from the
  onset.
- **Test data only:** pictures come from the Bahrain test, v4 test and Open Images test splits, and all sounds from
  UrbanSound8K fold 10.

| Category | Clips | What is in it |
|---|---|---|
| A1 seen and heard | 6 | ambulance picture + siren |
| A2 seen, heard + horns/music | 4 | ambulance + siren + horns, music, dogs or children on top |
| A3 hidden (heard only) | 5 | siren, only normal traffic in the picture |
| A4 seen, faint siren | 5 | ambulance picture, siren 0–6 dB under the traffic noise |
| N1 normal traffic | 4 | traffic pictures and noise |
| N2 white van | 4 | white vans from 3 s |
| N3 car horns | 4 | traffic + 3–5 horn bursts |
| N4 music / children / dogs | 4 | traffic + street sounds |
| N5 white van + horn | 4 | both at once |

## One-time test result

Every system uses the same 3-s warm-up and the same 2-of-3 smoothing. False alarms are alerts that switch on with no
ambulance: in the 20 no-ambulance clips (5 min) plus before the onset in the ambulance clips (1.4 min), 6.4 min in total.

![40 test clips](figures/test40_systems.png)

| System | Models | Ambulances caught (95% CI) | No-ambulance clips with a false alarm | False alarms / min | Median time to alert |
|---|---|---|---|---|---|
| Siren only (≥ 0.5) | v2 | 18/20 (0.70–0.97) | 5/20 | 1.41 | 2.8 s |
| Camera only (≥ 0.5) | v2 | 15/20 (0.53–0.89) | **0/20** | **0.00** | 0.2 s |
| **Fusion, rule v2** | **v2** | **17/20 (0.64–0.95)** | 5/20 | **0.94** | 3.2 s |
| Old smart rule (no warm-up) | v2 | 18/20 | 5/20 | 1.25 | 2.7 s |
| Siren only | v1 | 18/20 | 16/20 | 3.91 | 1.5 s |
| Camera only | v1 | 4/20 | 0/20 | 0.00 | 3.2 s |
| Fusion, rule v2 | v1 | 13/20 | 11/20 | 2.81 | 3.6 s |

Per category, models v2:

| Category | Siren only | Camera only | Fusion v2 |
|---|---|---|---|
| A1 seen and heard | 6/6 | 6/6 | 6/6 |
| A2 + horns/music | 3/4 | 4/4 | 3/4 |
| A3 hidden | 4/5 | 0/5 | 3/5 |
| A4 faint siren | 5/5 | 5/5 | 5/5 |
| N1 normal traffic | 2 false alarms | 0 | 2 |
| N2 white van | 2 | 0 | 2 |
| N3 car horns | 0 | 0 | 0 |
| N4 music / children / dogs | 0 | 0 | 0 |
| N5 white van + horn | 1 | 0 | 1 |

### What it shows

- **The retraining fixed what the review pointed at.**
  - With v2 models the camera finds 15/20 ambulances, against 4/20 with v1.
  - The siren no longer reacts to horns, dogs, music or children (0 false alarms in N3 and N4).
  - No white van fooled the camera: the highest camera score in any no-ambulance clip was 0.46.
- **Fusion v2 sits between the two single sensors.**
  - It has fewer false alarms than the siren alone (6 vs 9) and catches one ambulance fewer (17 vs 18).
  - The camera alone never gave a false alarm, but it misses every hidden ambulance (0/5). Only sound can catch those.
  - With 20 + 20 clips the confidence intervals overlap, so these differences are not significant.
- **All 6 fusion false alarms are "heard only" alerts on the traffic sound.**
  - In each one the siren stayed ≥ 0.8 for 1.2–3.4 s while the camera score was ≤ 0.05
    (N1 ×2, N2 ×2, N5 ×1, and once before the onset in A1).
  - The cause is siren v2 flagging engine idling (33% of fold-10 engine clips).
  - The camera cannot block these, because the rule lets a long siren alone raise an alert.
- **Fusion is slower** (3.2 s median) than the camera alone (0.2 s) or the siren alone (2.8 s): it waits for both, or
  for 1 s of steady siren.

### Limits

- **The clips are not real junction video.** They are still pictures with mixed sound.
- **The test is small.** There are 20 + 20 clips, from one run with one seed.
- **Few white-van negatives in training (18).** The Open Images train split needed more memory than Colab had, so the
  white vans came from the smaller validation split.
- **Choosing the hold time.** The 1 s was picked on only 12 dev clips, where 1, 2 and 3 s tied. Five of the six fusion
  false alarms had siren runs of 2 s or more.
- **Siren v2 is stricter, so it misses more sirens.** It caught 70% of ESC-50 sirens (v1: 97.5%), and missed the
  engine-masked sirens of the 4 old demo clips.
- **The test sounds are close to the training sounds.** All siren and noise sounds in the 40 clips come from
  UrbanSound8K fold 10, and v2 was trained on folds 1–8 of the same dataset, so the test may favour v2.
- **Next fix.** Train with more siren sources (ESC-50, sireNNet) and with sirens mixed under engines, so the model
  learns "siren + engine = siren" and not only "engine = not siren".

## Files

| File | What |
|---|---|
| `SIREN_v2_retrain_and_test.ipynb` | the notebook (final run's outputs) |
| `results/siren_test_v1_v2.csv`, `siren_flagged_per_class_v1_v2.csv`, `siren_v2_training_log.csv`, `siren_dataset_split.csv` | siren v2 |
| `results/camera_test_v1_v2.csv`, `camera_v2_results.csv`, `camera_v2_args.yaml`, `bahrain_split.json` | camera v2 |
| `results/rule_v2_dev_choice.csv`, `rule_v2_frozen.json` | rule v2, frozen with model hashes |
| `results/clips_dev.csv`, `clips_test.csv`, `clips/dev/`, `clips/test/` | the 12 dev and 40 test clips |
| `results/test_once_v2.csv`, `test_summary_v2.csv`, `test_per_category_v2.csv`, `test_signals_v1.csv`, `test_signals_v2.csv` | the one-time test, per clip and every 0.2 s |
| `results/summary_v2.json` | all key numbers |
| `../../detector/models/siren_cnn_v2.pt`, `../models/emergency_yolov8n_v2.onnx` (+ `.pt`) | the v2 models (the app uses them when present) |

## Check your own video

* **Colab:** [open `SIREN_v2_check_your_video.ipynb` in Colab](https://colab.research.google.com/github/AhmadBaabod/SIREN/blob/main/camera_fusion/v2/SIREN_v2_check_your_video.ipynb), Runtime → Run all, upload a video **with sound**. No GPU needed.
* **Local:** `python camera_fusion/v2/check_video.py my_video.mp4` (needs ffmpeg). Writes `my_video_checked.mp4` (boxes, scores, alert banner),
  `my_video_timeline.png` and `my_video_checks.csv` (one row per 0.2-s check).
* Same models and frozen rule v2 as the one-time test; on test clip `A3_hidden_heard_only_02` it gives the same first alert (7.4 s).
