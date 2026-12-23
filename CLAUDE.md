# SIREN — Smart Intersection Response & Emergency Navigation (CS4085 Deep Learning)

Course project for Dr. Naila Marir, Effat College of Engineering. A smart intersection that
(1) detects an approaching ambulance from camera images and siren audio, and
(2) forecasts traffic speed on nearby roads, then suggests the clearest route in one web app.

The user works on **Student 3 · Traffic Predictor** (`traffic_predictor/`).

## Project parts

| Part | Owner | Models | Data | Target to compare |
|---|---|---|---|---|
| Siren detector (`detector/`) + event log (`app/`) | Student 1 (Omar) | CNN on mel spectrograms (siren vs noise) | Large-scale Emergency Siren & Road Noise | Asif 2022 (97% audio) |
| Camera model + fusion (`camera_fusion/`) | Student 2 (Osama, GitHub Osvr7) | YOLOv8n (images), camera/siren fusion rule, live alert screen | Roboflow Emergency Vehicle Detection v4 | Noor 2024 (YOLOv8 P 0.976 / R 0.958) |
| Traffic predictor (`traffic_predictor/`) | Student 3 | LSTM baseline (time only) → GCN + GRU (T-GCN style) | METR-LA first, then PEMS-BAY | DCRNN: METR-LA MAE 2.77 @15 min, 3.15 @30 min (paper); 2.18 / 2.67 / 3.08 @5/15/30 (official README) |
| Smart route advisor (`smart_route_advisor/`) | Student 4 | Model selection, NetworkX route advisor on MTGNN forecasts, Streamlit demo | METR-LA | — |
| App (`app/`) | Team | Streamlit + Folium map, NetworkX shortest path | — | Time to alert, CPU FPS, false alarms |

Forecast horizons: **5, 15, 30 min** (= 1, 3, 6 steps of 5 min). Metrics: **MAE and RMSE**.
App must say the ambulance placement on a METR-LA sensor is a simulated scenario.
Deliverables: one Colab notebook per student that runs end to end, short report with
results table (paper vs baseline vs best model), shared GitHub repo, 2-min demo video.

## Repo layout

**Each part is a self-contained top-level folder** (own notebooks, `data/`, `figures/`, README,
requirements). Never put a part's files at the repo root; more parts will be added later (Student 1's siren detector, the team app).

```
traffic_predictor/   Student 3 (this user)
  traffic_predictor.ipynb       THE single notebook (brief: one Colab notebook per student, runs start
                                to end). Parts: A data check (done), B MTGNN/DCRNN pipeline (done),
                                C LSTM (done), D GCN + GRU = T-GCN (trained), D5 T-GCN v2 (trained),
                                E MTGNN re-implementation (trained), F results (done), G PEMS-BAY transfer
                                test of the METR-LA LSTM (done). D/D5/E trained on Kaggle, see below.
                                Add new work as new parts here,
                                not as new notebooks; all code inline so Colab needs no repo clone.
  data/README.md                sources; data/raw/ is gitignored, downloaded by the notebook
  data/processed/               small derived files (*.npy gitignored)
  models/                       <name>.pt best weights + <name>_checkpoint.pt (committed, small)
  results.csv                   summary table written at the end of the notebook
  REPORT.md / REPORT.pdf        the written report (brief's deliverable 2). Source of truth = the claude.ai doc
                                https://claude.ai/artifact/GcF4E9aMVnPQ49GMmzM8To; REPORT.pdf is its PDF export,
                                REPORT.md the same text with image links to figures/. Update all three together.
  figures/                      plots for the report
camera_fusion/       Student 2 (Osama): YOLOv8n camera model, camera/siren fusion, alert screen
smart_route_advisor/ Student 4: route advisor + Streamlit demo, uses traffic_predictor's models
detector/            Student 1 (Omar): siren CNN, score_audio (detector/audio.py re-exports it for the alert screen)
app/                 Student 1 (Omar): Streamlit alert event log
```

## METR-LA facts (from part A of the notebook)

- 34,272 steps × 207 sensors, 2012-03-01 → 2012-06-27, 5-min grid with no gaps.
- `node_values.npy` is (time, sensor, [speed mph, time-of-day 0–1]); matches `metr-la.h5` exactly.
- **Zero = missing**, not stopped traffic: 575,302 / 7,094,304 readings (8.11%).
  77% of zeros come from 2,148 steps where all 207 sensors are 0. Every sensor has zeros;
  worst sensor 718076 is 20.1% missing. Per-sensor table: `traffic_predictor/data/processed/metr_la_missing_per_sensor.csv`.
- PyG `METRLADatasetLoader` z-scores with zeros included (mean 53.72, std 20.26), so a missing
  reading becomes the constant −2.652 in `loader.X`. Clean stats: mean 58.46, std 13.02.

## Conventions for the traffic predictor (copy MTGNN, the strongest reference model)

User decision: follow the strongest model's pipeline exactly. MTGNN (KDD 2020; METR-LA MAE 2.69 @15 min,
3.05 @30 min) uses DCRNN's data script, so this also matches DCRNN. All of it is in part B of the notebook
(checked to produce DCRNN's exact samples: 23,974 / 3,425 / 6,850 windows).

- Zeros stay in the inputs as 0. No imputation (filling them is only an optional extra experiment).
- Features: speed + time of day. Windows 12 in → 12 out. Windows split in time order 70/10/20.
- Z-score only the speed channel of the inputs with train-input mean/std, zeros included
  (mean 54.406, std 19.494). Targets stay in mph; inverse-transform model output before the loss.
- Loss = masked MAE (`null_val=0`); metrics = masked MAE / RMSE / MAPE at 5/15/30 min
  (output step index 0/2/5). Clip gradients at 5. MTGNN also uses curriculum learning.
- Never score with unmasked metrics or the PyG Temporal example's plain MSE: not comparable.
- Test split has 12.1% zero targets (train 7.1%).

## Training tools (part C1, reused by parts D and E)

- `fit(model, name, max_epochs=30, lr=1e-3, patience=5, clip=5.0, weight_decay=0.0, cl_step=None)`: Adam,
  masked MAE on inverse-transformed output, keeps best val weights. `patience=None` = no early stopping.
  `cl_step` = MTGNN curriculum (loss on first `task_level` steps, +1 every `cl_step` batches; state keeps
  `iter`/`task_level`). Saves `models/<name>_checkpoint.pt` every epoch and resumes from it; best weights in
  `models/<name>.pt`. Both are written with `save_atomic` (.part file + rename), checkpoint first; the checkpoint
  also holds the best weights (`"best"`) and resuming rewrites `<name>.pt` from it. A finished checkpoint means rerunning the notebook just loads the model.
- `fetch_trained(name)` (called by `fit`) downloads `models/<name>*.pt` from GitHub `main` raw if missing locally,
  so Colab doesn't retrain the LSTM.
- `MTGNN_RECIPE = dict(max_epochs=100, lr=1e-3, weight_decay=1e-4, clip=5.0, patience=None, cl_step=2500)`,
  from MTGNN's train.py/trainer.py; used for parts D and E (user decision: "mimic the lowest-error model").
- On Colab, ROOT = `/content/drive/MyDrive/SIREN/traffic_predictor` (Drive mounted in part A) so checkpoints
  survive disconnects. On Kaggle (`IN_KAGGLE`, detected by `KAGGLE_KERNEL_RUN_TYPE`), ROOT =
  `/kaggle/working/traffic_predictor`; run with Save & Run All (12 h limit, needs GPU + Internet on), and to resume
  add the previous version's output as input: `fetch_trained` copies `/kaggle/input/**/models/<name>*.pt` first.
  Kaggle was added because Colab had no free T4 on 2026-11-25 (user decision). The user uploads trained `models/*.pt`, `results.csv`, figures back to GitHub.
- `predict(model, loader)` returns mph predictions and targets; `horizon_report` scores them;
  add each model to `results` so the final `summary` / `results.csv` picks it up.
- `QUICK_CHECK = True` runs a tiny smoke test instead of full training.
- Cost here (4-core CPU, no GPU): LSTM about 3.5 min/epoch, 30 epochs ≈ 1 h 50 min including the notebook.
  T-GCN and MTGNN take roughly 10+ min/epoch on this CPU, so 100 epochs need a GPU (user decision).
  Kaggle T4 (2026-11-25 run, notebook `ahmadbabood2/notebookdf075be152`, version 1): T-GCN 12 s/epoch, MTGNN
  162 s/epoch; whole notebook ≈ 4 h 50 min. The models/, results.csv, figures and the notebook's outputs in the
  repo come from that run.
- To refresh outputs here without training D/E: run only the cells before part D with nbclient
  (`execute_cell` per cell up to the `## D.` markdown cell), leaving D–F without outputs.
- Run the notebook headless with
  `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 traffic_predictor/traffic_predictor.ipynb`.

## Results so far (test split, masked MAE in mph)

| Model | 5 min | 15 min | 30 min |
|---|---|---|---|
| FC-LSTM (DCRNN paper Table 2) | – | 3.44 (RMSE 6.30) | 3.77 (RMSE 7.23) |
| DCRNN paper / official README | – / 2.18 | 2.77 / 2.67 | 3.15 / 3.08 |
| MTGNN paper | – | 2.69 | 3.05 |
| Naive repeat-last-reading (ours) | 2.81 | 3.50 | 4.21 |
| LSTM baseline (ours, part C) | 2.40 | 3.01 | 3.62 |
| T-GCN (ours, part D) | 2.95 | 3.45 | 4.02 |
| T-GCN v2 (ours, part D5) | 2.252 | 2.739 (RMSE 5.29) | 3.159 (RMSE 6.45) |
| MTGNN re-implementation (ours, part E) | 2.26 | 2.689 (RMSE 5.16) | 3.052 (RMSE 6.15) |

MTGNN rebuild equals the paper's MAE (one run vs the paper's 10-run mean) and beats DCRNN; best val 2.744.
T-GCN is behind the LSTM at every horizon (best val 3.713, still improving at epoch 100; curriculum reached 12
steps only at epoch 73).

T-GCN v2 result (Kaggle T4, notebook `ahmadbabood2/notebook23b80212dd` version 1, 2026-11-26; only v2 trained,
the other models were fetched from GitHub; ≈ 3 min/epoch, run 5 h 05 min): best val 2.838; test MAE 2.25 / 2.74 / 3.16
at 5 / 15 / 30 min. Beats T-GCN by 0.7–0.9 and the LSTM, matches the DCRNN paper (2.77 / 3.15), best of all at
5 min by 0.01, behind MTGNN from 15 min on (gap grows to ≈ 0.2 at 60 min). MTGNN stays the app's model.

T-GCN v2 (part D5, model name `tgcn_v2`, user decision): DCRNN-style DCGRU encoder–decoder on the
road graph. Diffusion conv with DCRNN's dual random walk, supports (D^-1 A)^T and (D_in^-1 A^T)^T, K = 2 with its
`2 P x1 - x0` recurrence; 2 layers × 64 hidden (DCRNN's METR-LA setting, not the 128 first floated); decoder
input = last prediction (GO = 0) + known time of day of the predicted step (tod + (t+1)/288 mod 1); gate bias 1.0,
xavier_normal. 373,313 params (DCRNN ≈ 372k). Same data / masked loss / MTGNN_RECIPE as the others; no scheduled
sampling. CPU tests pass (shapes, supports, decoder time of day, overfits a batch, works with `fit` + curriculum);
about 56 min/epoch on this CPU, so train on Kaggle (other models download from GitHub, only v2 trains).

PEMS-BAY (part G, user decision 2026-11-26: only the zero-shot test of the METR-LA LSTM, no PEMS-BAY training).
Data = DCRNN's `pems-bay.h5` from Zenodo record 4263971 (MD5 bfa47e6ee7cc2d665e9b62c0c95c0b41; key "speed", same old
pandas layout); 52,116 × 325, 2017-01-01 → 06-30, one 65-min gap in the grid (ignored like DCRNN), 0.0031% zeros,
mean 62.62 / std 9.59. Windows 36,465 / 5,209 / 10,419 (DCRNN's). Results (`results_pems_bay.csv`, masked MAE
5/15/30): naive 0.97 / 1.59 / 2.17; LSTM as trained (METR-LA scaler) 1.06 / 1.58 / 2.07; LSTM rescaled to PEMS-BAY
train stats (62.736 / 9.438) 2.66 / 2.96 / 3.16 (fails: congestion < 36 mph sits where METR-LA's missing-value z of
−2.79 is). Papers trained on PEMS-BAY, checked in the PDFs: FC-LSTM 2.05 / 2.20, DCRNN 1.38 / 1.74 (RMSE 2.95 / 3.97),
MTGNN 1.32 / 1.65 (RMSE 2.79 / 3.74). Part G outputs in the notebook were produced on the local CPU (≈ 1 min).

Parts D/E details: T-GCN cell copied from lehaifeng/T-GCN PyTorch code (hidden 64, 2 inputs,
normalised adjacency D^-1/2 (A+I)^T D^-1/2 from PyG's `adj_mat.npy` = DCRNN `adj_mx.pkl`, same sensor order as the
h5, checked), 13,644 params. MTGNN rebuilt from nnzhan/MTGNN net.py/layer.py with METR-LA defaults (k 20, node
dim 40, 3 layers, 32/32/64/128 channels, dropout 0.3, gcn depth 2, prop alpha 0.05, tanh alpha 3):
402,284 params + 3,168 for unused residual convs = 405,452, the original's count.

Paper numbers were checked against the papers' LaTeX tables. LSTM: one shared LSTM(2→64, 2 layers) + Linear(64→12)
per sensor, 51,468 params, 30 epochs (hit the cap, val still slowly improving), best val 3.29.

## Environment gotchas

- `torch-geometric-temporal` imports `torch_sparse` at package level; install it with `--no-deps`
  and register a stub module if `torch_sparse` is missing (see the notebook's import cell).
  GConvGRU / TGCN layers don't need it.
- Pass an **absolute** `raw_data_dir` to `METRLADatasetLoader` (it double-joins relative paths).
- `metr-la.h5` is an old pandas/py2 file: `pd.read_hdf` fails, read `df/axis0`, `df/axis1`,
  `df/block0_values` with `h5py`.
- In the cloud dev container the Box download URL is blocked; notebooks fall back to GitHub
  mirrors (raw.githubusercontent.com / media.githubusercontent.com for LFS). Local venv: `.venv/`.
- Notebooks set `ROOT` to the `traffic_predictor/` folder (works from inside it, from the repo root,
  or on Colab where ROOT = cwd) and keep all paths under it.

## Working with Gemini

- The user sometimes has Claude write prompts to Gemini through Claude in Chrome
  (gemini.google.com/app, already signed in).
