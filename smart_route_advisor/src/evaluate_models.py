"""Evaluate the four saved models and select one for SIREN. No training, no notebook needed.

Run from ``smart_route_advisor/``::

    python -m src.evaluate_models                 # CPU is enough; roughly 1 hour on one core
    python -m src.evaluate_models --device cuda   # same results, faster, if a GPU is available
    python -m src.evaluate_models --quick 128     # 128-window smoke test, writes nothing
    python -m src.evaluate_models --noise-seeds 0 # skip the MTGNN sensitivity step

Order of work (this order is the protocol):
  1. data: same chronological split, windows, scaler and masking as the notebook (checked, not assumed);
  2. VALIDATION: score all four models on the validation split only;
  3. SELECTION: ``evaluation.select_model`` picks one from the validation numbers and the decision is written to
     ``results/selection.json`` BEFORE any test window is scored;
  4. TEST: score the selected model, then the others (reported for completeness, never used to choose);
  5. checks: compare with the notebook's ``results.csv``; MTGNN graph-noise sensitivity (seeds 0..N-1).
Outputs go to ``results/``: model_comparison.csv, per_horizon_results.csv, selection.json,
reproduction_check.csv, mtgnn_noise_sensitivity.csv, mtgnn_noise_sensitivity_summary.csv, run_info.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import evaluation as ev
from .config import MODEL_LABELS, MODEL_NAMES, REPORT_MINUTES, RESULTS_DIR, ROOT, SCALER_MEAN, SCALER_STD
from .data_loader import StandardScaler, WindowDataset, load_metr_la, split_starts, target_rows
from .models import count_parameters, load_model, random_walk, tgcn_adjacency

EXPECTED_WINDOWS = {"train": 23974, "val": 3425, "test": 6850}      # the notebook asserts these
NOTEBOOK_LABELS = {"lstm": "LSTM baseline (ours)", "tgcn": "GCN + GRU, T-GCN (ours)",
                   "tgcn_v2": "T-GCN v2: diffusion GCN + GRU enc-dec (ours)",
                   "mtgnn": "MTGNN re-implementation (ours)"}
NOTEBOOK_MINUTES = {"5 min": 5, "15 min": 15, "30 min": 30}


def log(msg: str) -> None:
    print(msg, flush=True)


def score(model, dataset, scaler, args, seed: int):
    """Predict a split with a fixed torch seed and return (per-step table, overall dict)."""
    torch.manual_seed(seed)
    preds, labels = ev.predict_windows(model, dataset, scaler, args.batch_size, args.device, args.quick)
    return ev.metrics_by_step(preds, labels), ev.overall_metrics(preds, labels)


def check_graph_buffers(models: dict, run_info: dict) -> None:
    """Do the graph matrices stored inside the saved T-GCN / T-GCN v2 weights equal those built from adj_mat.npy?"""
    try:
        from .graph_builder import load_adjacency_from_zip
        adj = load_adjacency_from_zip()
    except Exception as exc:                                   # offline: report instead of failing the run
        run_info["graph_buffers_match_adj_mat"] = f"not checked ({type(exc).__name__}: {exc})"
        return
    m1, m2 = models["tgcn"], models["tgcn_v2"]
    run_info["graph_buffers_match_adj_mat"] = {
        "tgcn_L_max_abs_diff": float((m1.L.cpu() - tgcn_adjacency(adj)).abs().max()),
        "tgcn_v2_P_fwd_max_abs_diff": float((m2.P_fwd.cpu() - random_walk(adj).T).abs().max()),
        "tgcn_v2_P_bwd_max_abs_diff": float((m2.P_bwd.cpu() - random_walk(np.asarray(adj).T).T).abs().max()),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0, help="torch seed for every scored pass (matters for MTGNN only)")
    ap.add_argument("--noise-seeds", type=int, default=5, help="MTGNN inference-noise sensitivity over seeds 0..N-1 (0 = skip)")
    ap.add_argument("--quick", type=int, default=None, help="score only the first N windows of each split; writes nothing")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    args = ap.parse_args(argv)
    out = None if args.quick else args.out
    if out:
        os.makedirs(out, exist_ok=True)
    run_info = {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
                "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(), "device": args.device,
                "seed": args.seed, "batch_size": args.batch_size, "quick_windows": args.quick,
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ------------------------------------------------------------------ 1. data and protocol checks
    log("1. data and protocol checks")
    data = load_metr_la()
    starts = split_starts(len(data))
    sizes = {k: len(v) for k, v in starts.items()}
    assert len(data) != 34272 or sizes == EXPECTED_WINDOWS, f"split sizes {sizes} differ from the notebook"
    fitted = StandardScaler.fit_train_inputs(data, starts["train"])
    assert abs(fitted.mean - SCALER_MEAN) < 1e-6 and abs(fitted.std - SCALER_STD) < 1e-6, \
        f"config scaler ({SCALER_MEAN}, {SCALER_STD}) differs from the one fitted on train inputs ({fitted.mean}, {fitted.std})"
    scaler = StandardScaler()
    zero_share = {k: float((data[target_rows(v), :, 0] == 0).mean()) for k, v in starts.items()}
    log(f"   windows {sizes} | scaler {scaler.mean:.3f} / {scaler.std:.3f} (matches the train-input fit) | "
        f"missing targets {{{', '.join(f'{k}: {100 * v:.2f}%' for k, v in zero_share.items())}}}")
    run_info.update(windows=sizes, missing_target_share=zero_share, scaler_fitted=[fitted.mean, fitted.std])
    ds = {k: WindowDataset(data, starts[k], scaler) for k in ("val", "test")}
    del data

    models = {n: load_model(n, device=args.device) for n in MODEL_NAMES}
    check_graph_buffers(models, run_info)
    info = {n: {"params": count_parameters(m), "file_kb": os.path.getsize(ROOT / "models" / f"{n}.pt") / 1024}
            for n, m in models.items()}
    log("   loaded: " + ", ".join(f"{MODEL_LABELS[n]} ({info[n]['params']:,} params)" for n in MODEL_NAMES))

    # ------------------------------------------------------------------ 2. validation + timing
    log("2. validation split (all four models)")
    steps_rows, val = [], {}
    one = torch.stack([ds["val"][i][0] for i in range(1)]).to(args.device)
    many = torch.stack([ds["val"][i][0] for i in range(min(64, len(ds["val"])))]).to(args.device)
    for n, m in models.items():
        t0 = time.time()
        per_step, overall = score(m, ds["val"], scaler, args, args.seed)
        steps_rows.append(per_step.assign(split="val", model=n))
        t1, t64 = ev.time_inference(m, one, repeats=10), ev.time_inference(m, many, repeats=3)
        val[n] = {"mae_all": overall["mae"], "rmse_all": overall["rmse"],
                  **{f"mae_{mm}": ev.at_minutes(per_step, mm)["mae"] for mm in REPORT_MINUTES},
                  **{f"rmse_{mm}": ev.at_minutes(per_step, mm)["rmse"] for mm in REPORT_MINUTES},
                  "ms_single": t1["median_ms"], "ms_batch64": t64["median_ms"]}
        log(f"   {MODEL_LABELS[n]:9s} val MAE(12 steps) {overall['mae']:.4f} | 15/30/60 min "
            f"{val[n]['mae_15']:.3f}/{val[n]['mae_30']:.3f}/{val[n]['mae_60']:.3f} | RMSE(12) {overall['rmse']:.3f} | "
            f"1 window {t1['median_ms']:.0f} ms | {time.time() - t0:.0f}s")
    val_df = pd.DataFrame(val).T

    # ------------------------------------------------------------------ 3. selection (validation only)
    sel = ev.select_model(val_df)
    chosen = sel["selected"]
    log(f"3. SELECTION from validation only: {MODEL_LABELS[chosen]}  ({sel['rule']}; "
        f"gap to the runner-up {sel['gap_best_to_second_mph']:.3f} mph)")
    if out:
        with open(os.path.join(out, "selection.json"), "w") as f:
            json.dump({**sel, "selected_label": MODEL_LABELS[chosen], "decided_before_test": True,
                       "validation": val_df.round(5).to_dict("index")}, f, indent=2)

    # ------------------------------------------------------------------ 4. test (selected model first)
    log("4. test split (selected model first; the others are reported, not used to choose)")
    test = {}
    for n in [chosen] + [x for x in MODEL_NAMES if x != chosen]:
        per_step, overall = score(models[n], ds["test"], scaler, args, args.seed)
        steps_rows.append(per_step.assign(split="test", model=n))
        test[n] = {"mae_all": overall["mae"], "rmse_all": overall["rmse"],
                   **{f"mae_{mm}": ev.at_minutes(per_step, mm)["mae"] for mm in REPORT_MINUTES},
                   **{f"rmse_{mm}": ev.at_minutes(per_step, mm)["rmse"] for mm in REPORT_MINUTES}}
        log(f"   {MODEL_LABELS[n]:9s} test MAE 15/30/60 min {test[n]['mae_15']:.3f}/{test[n]['mae_30']:.3f}/"
            f"{test[n]['mae_60']:.3f} | RMSE {test[n]['rmse_15']:.3f}/{test[n]['rmse_30']:.3f}/{test[n]['rmse_60']:.3f}"
            + ("   <- selected model, final performance" if n == chosen else ""))
    per_horizon = pd.concat(steps_rows, ignore_index=True)[
        ["split", "model", "step", "minutes", "mae", "rmse", "mape_pct", "valid_targets"]]

    comparison = pd.DataFrame([{
        "model": n, "label": MODEL_LABELS[n], "selected": n == chosen,
        "parameters": info[n]["params"], "file_kb": round(info[n]["file_kb"], 1),
        "val_mae_all_steps": val[n]["mae_all"], "val_rmse_all_steps": val[n]["rmse_all"],
        **{f"val_mae_{mm}min": val[n][f"mae_{mm}"] for mm in REPORT_MINUTES},
        **{f"val_rmse_{mm}min": val[n][f"rmse_{mm}"] for mm in REPORT_MINUTES},
        **{f"test_mae_{mm}min": test[n][f"mae_{mm}"] for mm in REPORT_MINUTES},
        **{f"test_rmse_{mm}min": test[n][f"rmse_{mm}"] for mm in REPORT_MINUTES},
        "test_mae_all_steps": test[n]["mae_all"], "test_rmse_all_steps": test[n]["rmse_all"],
        "cpu_ms_1_window": val[n]["ms_single"], "cpu_ms_64_windows": val[n]["ms_batch64"],
    } for n in MODEL_NAMES]).round(4)

    # ------------------------------------------------------------------ 5a. reproduction check
    repro = []
    try:
        nb = pd.read_csv(ROOT / "results.csv", header=[0, 1], index_col=0)
        ps = per_horizon[per_horizon["split"] == "test"]
        for n in MODEL_NAMES:
            for col, mm in NOTEBOOK_MINUTES.items():
                row = ps[(ps["model"] == n) & (ps["minutes"] == mm)].iloc[0]
                for metric in ("MAE", "RMSE"):
                    ref, mine = float(nb.loc[NOTEBOOK_LABELS[n], (col, metric)]), float(row[metric.lower()])
                    repro.append({"model": n, "minutes": mm, "metric": metric, "notebook_results_csv": ref,
                                  "reproduced": round(mine, 3), "difference": round(mine - ref, 3)})
        repro = pd.DataFrame(repro)
        log(f"5a. reproduction vs results.csv: max |difference| = {repro['difference'].abs().max():.3f} mph "
            f"(MTGNN {repro[repro.model == 'mtgnn']['difference'].abs().max():.3f}, others "
            f"{repro[repro.model != 'mtgnn']['difference'].abs().max():.3f})")
    except Exception as exc:
        repro = pd.DataFrame()
        log(f"5a. reproduction check skipped: {type(exc).__name__}: {exc}")

    def write_outputs(sens=None, summary=None) -> None:
        """Write whatever is finished so far. Called after the test split and again after the sensitivity run."""
        if not out:
            return
        comparison.to_csv(os.path.join(out, "model_comparison.csv"), index=False)
        per_horizon.round(5).to_csv(os.path.join(out, "per_horizon_results.csv"), index=False)
        if len(repro):
            repro.to_csv(os.path.join(out, "reproduction_check.csv"), index=False)
        if sens is not None and len(sens):
            sens.to_csv(os.path.join(out, "mtgnn_noise_sensitivity.csv"), index=False)
            summary.to_csv(os.path.join(out, "mtgnn_noise_sensitivity_summary.csv"))
        run_info["last_written"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(out, "run_info.json"), "w") as f:
            json.dump(run_info, f, indent=2)
        log(f"   wrote results to {out}")

    write_outputs()                                    # core results are on disk before the long sensitivity run

    # ------------------------------------------------------------------ 5b. MTGNN graph-noise sensitivity
    # Same trained weights, different torch seeds for the graph learner's inference-time noise. This measures how
    # stable the MTGNN predictions are; it is NOT a retraining-seed study (each model was still trained once).
    if args.noise_seeds > 0:
        seeds = list(range(args.noise_seeds))
        log(f"5b. MTGNN graph-noise sensitivity: seeds {seeds}, validation and test")
        rows = []
        for seed in seeds:
            for split in ("val", "test"):
                per_step, overall = score(models["mtgnn"], ds[split], scaler, args, seed)
                rows.append({"seed": seed, "split": split, "mae_all": overall["mae"], "rmse_all": overall["rmse"],
                             **{f"mae_{mm}": ev.at_minutes(per_step, mm)["mae"] for mm in REPORT_MINUTES},
                             **{f"rmse_{mm}": ev.at_minutes(per_step, mm)["rmse"] for mm in REPORT_MINUTES}})
        sens = pd.DataFrame(rows)
        # determinism check: the pass with the official seed must reproduce the official numbers exactly
        if args.seed in seeds:
            for split, official in (("val", val["mtgnn"]["mae_all"]), ("test", test["mtgnn"]["mae_all"])):
                same = float(sens[(sens.seed == args.seed) & (sens.split == split)]["mae_all"].iloc[0]) == official
                run_info[f"seed{args.seed}_repeat_identical_{split}"] = bool(same)
                log(f"   repeat of the official seed ({args.seed}) on {split} identical to the main run: {same}")
        cols = ["mae_all", "mae_15", "mae_30", "mae_60", "rmse_all", "rmse_15", "rmse_30", "rmse_60"]
        summary = sens.groupby("split")[cols].agg(["mean", "std", "min", "max"])
        for split in ("val", "test"):
            s = sens[sens["split"] == split]
            log(f"   {split}: MAE(12 steps) mean {s['mae_all'].mean():.4f}, std {s['mae_all'].std():.4f}, "
                f"min {s['mae_all'].min():.4f}, max {s['mae_all'].max():.4f}")
        sens = sens.round(5)
        run_info["noise_sensitivity_seeds"] = seeds
        run_info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_outputs(sens, summary.round(5))
    else:
        run_info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_outputs()
    if not out:
        log("quick run: nothing written")


if __name__ == "__main__":
    main()
