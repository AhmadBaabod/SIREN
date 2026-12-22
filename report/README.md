# SIREN paper (LaTeX, IEEE conference template)

Conference paper for IMACS 2027, revised on 2026-12-17 after Dr. Naila Marir's review (Steps 1–2), and on 2026-12-22 after
her second review: retrained models (v2), rule v2 and a one-time test on 40 new clips (`camera_fusion/v2/`).
Main contribution: fusion of siren sound and camera; traffic forecasting and routing are one short section.

- `SIREN_report.pdf`: the compiled paper
- `SIREN_report_Dr.pdf` / `main_dr.tex`: same paper for Dr. Marir, with the code, demo video and website links on the title page
- `main.tex`: source (IEEE `conference` class, `IEEEtran.cls` V1.8b included; references are written in `main.tex`)
- `figures/`: figures used by the paper (`test40_systems.png` = the 40-clip test, `bahrain_examples.jpg` = camera v1 on Bahrain)
- `SIREN_report_overleaf.zip`: upload in Overleaf with New Project → Upload Project; compiler pdfLaTeX

Hide the author names for a double-blind first submission: set `\anonymoustrue` near the top of `main.tex`.

Where each number comes from:

| Number | Source |
|---|---|
| Camera v1 / v2 on Roboflow test, Bahrain test split, white vans, look-alikes | `camera_fusion/v2/results/camera_test_v1_v2.csv` |
| Siren v1 / v2 on UrbanSound8K fold 10 and the siren-dataset test part; share flagged per class | `camera_fusion/v2/results/siren_test_v1_v2.csv`, `siren_flagged_per_class_v1_v2.csv` |
| Siren v1 own split and sireNNet (0.979) | `detector/README.md` (Student 1) |
| Dataset counts (1,834 files, Bahrain 1,382 / 190 / 103, white vans 18 / 63) | `camera_fusion/v2/results/siren_dataset_split.csv`, `bahrain_split.json`, notebook outputs |
| Rule v2, L = 1 s, frozen with model hashes | `camera_fusion/v2/results/rule_v2_dev_choice.csv`, `rule_v2_frozen.json` |
| 40-clip test: caught, false alarms, time to alert, per kind | `camera_fusion/v2/results/test_summary_v2.csv`, `test_per_category_v2.csv`, `test_once_v2.csv` |
| Fusion false alarms: siren run length, camera score | `camera_fusion/v2/results/test_signals_v2.csv` |
| Time per check (v2 models + rule v2) | `camera_fusion/v2/results/system_timing_v2.json` (`camera_fusion/v2/time_full_system_v2.py`) |
| METR-LA MAE | `smart_route_advisor/results/model_comparison.csv`, `traffic_predictor/results.csv` |
| Routing 174 / 272 / 500, median gain | `smart_route_advisor/PHASE4_ROUTE_ADVISOR.md` (survey) |

The earlier course-report version (ACL format) is in the git history; `acl.sty`, `acl_natbib.bst` and
`references.bib` belong to it and are no longer used.
