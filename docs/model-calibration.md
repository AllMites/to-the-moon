# Model calibration (lane M3)

Real data. Command: `python -m ttm.model --real --predict-every 1 --train-every 5 --out data/predictions_m3.parquet`.
Wall time: 225.6 s (fixed isotonic run), 227.2 s (`auto`, the default). 16 folds 2011..2026, 914,446 rows.

## What changed

- **Inner validation slice.** For each fold, the last 365 days of the training rows. The rest is purged so every label ends before the slice starts. Early stopping, hyperparameter choice and the calibrator use only this slice. Test-fold labels and returns are never used.
- **Regularisation.** 8 candidates per fold: rank-only or raw+rank features, `num_leaves` 7/15, `min_child_samples` 100/400. Every candidate uses bagging and feature fraction 0.7, L2 10, lr 0.05 and early stopping (50 rounds, max 500 trees). The best by slice log loss is refitted on all training rows with its tree count. The chosen values per fold are in the meta json as `hp_1y` / `hp_10y`.
- **Rank features.** Per-symbol market features ranked within each day. Macro and news features are market-wide, so they are not ranked.
- **Calibration.** `auto` fits none, Platt and isotonic on the earlier half of the slice and scores each by Brier on the later half. The lowest wins. Folds 2011-2012 are too short for a purged slice, so they run a fallback model, uncalibrated (`selected=False`). This is also true of every 10y fold.

## Results: same 139,754 labeled test rows, folds 2011-2025

Outperformance base rate on these rows: 0.275. **The Brier score of always predicting that constant is 0.1995, and no model below beats it.**

| bin | run 2 n | run 2 out | new raw n | new raw out | new calibrated (auto) n | auto out |
|---|---|---|---|---|---|---|
| 0.0-0.1 | 9,896 | 0.241 | 614 | 0.225 | 614 | 0.225 |
| 0.1-0.2 | 35,399 | 0.252 | 19,972 | 0.248 | 23,479 | 0.241 |
| 0.2-0.3 | 49,665 | 0.284 | 92,120 | 0.279 | 78,048 | 0.288 |
| 0.3-0.4 | 28,357 | 0.282 | 21,055 | 0.266 | 25,104 | 0.245 |
| 0.4-0.5 | 11,745 | 0.316 | 4,966 | 0.323 | 6,355 | 0.290 |
| 0.5-0.6 | 3,411 | 0.314 | 832 | 0.477 | 3,511 | 0.310 |
| 0.6-0.7 | 1,013 | 0.266 | 192 | 0.380 | 1,458 | 0.422 |
| 0.7-0.8 | 231 | 0.203 | 3 | 0.000 | 629 | 0.455 |
| 0.8-0.9 | 36 | 0.139 | - | - | 61 | 0.426 |
| 0.9-1.0 | 1 | 0.000 | - | - | 495 | 0.388 |
| **Brier** | **0.2093** | | **0.2023** | | **0.2073** | |

A fixed isotonic calibrator (the first attempt) scored Brier **0.2365**, the worst of all. Its 0.9-1.0 bin held 6,980 rows that realized 0.232.

## Reading it honestly

- **Regularisation helped.** Raw Brier fell from 0.2093 to 0.2023. Predictions now concentrate near the base rate. The high-p tail is no longer anti-predictive: at 0.5-0.7, raw realizes 38-48%, where run 2 realized 27-31%. Bins 0.0-0.4 are still flat at about 22-28%, so the low end carries almost no ranking signal.
- **Post-hoc calibration did not help out of sample.** Pooled Brier is 0.2073 calibrated against 0.2023 raw. A map fitted on one year's slice does not transfer to the next year. That points to a regime shift, plus the gap between the inner model and the refitted final model. Calibrated p >= 0.9 (495 rows) realizes 0.39, so a sparse slice still produces overconfident plateaus.
- **No model beats the constant base rate** (0.1995). The signal is weak at best.
- **The chosen hyperparameters are unstable** across folds, both early-stopped tree counts (1 to 164) and the calibrator picks. That is consistent with near-noise data.
- **Grader on `runs_predyears`, run 2 vs new auto:** agreement 0.472 vs 0.405, luck/skill share agreed 0.509 vs 0.424. These scores also move with the sizing: buy 43% / sell 18% / hold 39%, against run 2's 45 / 38 / 17. They are not evidence of skill either way.

## Open choice (not made here)

`--calibration none` would have given the best pooled Brier on these folds. Switching to it because of this table would mean choosing on test folds, so the default stays `auto`. Run 3 can set `none` if you decide so, and should say why.
