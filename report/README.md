# SIREN paper (LaTeX, IEEE conference template)

Conference paper for IMACS 2027, revised on 2026-12-17 after Dr. Naila Marir's review (Steps 1–2).
Main contribution: fusion of siren sound and camera; traffic forecasting and routing are one short section.

- `SIREN_report.pdf`: the compiled paper
- `SIREN_report_Dr.pdf` / `main_dr.tex`: same paper for Dr. Marir, with the code, demo video and website links on the title page
- `main.tex`: source (IEEE `conference` class, `IEEEtran.cls` V1.8b included; references are written in `main.tex`)
- `figures/`: figures used by the paper (`demo_signals_final.png` = scores with the final siren model)
- `SIREN_report_overleaf.zip`: upload in Overleaf with New Project → Upload Project; compiler pdfLaTeX

Hide the author names for a double-blind first submission: set `\anonymoustrue` near the top of `main.tex`.

Where each number comes from:

| Number | Source |
|---|---|
| Camera P / R / F1 / mAP, Bahrain, look-alikes | `camera_fusion/results/camera_results.csv`, `results_summary.json` |
| Siren model on ESC-50 fold 5 | `detector/README.md` (run with `camera_fusion/live_demo.ipynb`, section 4) |
| Fusion: detected, false alarms, time to alert | `camera_fusion/results/final_siren/` (`camera_fusion/tools/fusion_final_siren.py`) |
| Time per check (camera + siren + fusion) | `camera_fusion/results/final_siren/system_timing.json` (`tools/time_full_system.py`) |
| METR-LA MAE | `smart_route_advisor/results/model_comparison.csv`, `traffic_predictor/results.csv` |
| Routing 174 / 272 / 500, median gain | `smart_route_advisor/PHASE4_ROUTE_ADVISOR.md` (survey) |

The earlier course-report version (ACL format) is in the git history; `acl.sty`, `acl_natbib.bst` and
`references.bib` belong to it and are no longer used.
