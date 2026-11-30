# Figures and tables for Paper 1

The evaluation lane must script every item below and write it to this directory with the exact filename. Every number in `paper/paper.md` is a `{{placeholder}}` filled from the scripted output. Do not hand-edit outputs. Figures are SVG, tables are CSV with one header row.

| File | Kind | Content |
|---|---|---|
| `fig01_pipeline.svg` | Figure | Pipeline: replay engine, archetype agents, decision log, information-at-date features, grader, walk-forward split. |
| `fig02_archetype_equity.svg` | Figure | Equity curves of each archetype on the PSEi and top-N PSE stocks over the replay window, with fees and tax applied. |
| `fig03_grade_by_archetype.svg` | Figure | Distribution of decision grades by archetype at the 1 year horizon. Held-out archetypes marked. |
| `fig04_grade_by_horizon.svg` | Figure | Grades at 1 year versus 10 years for the same decisions. |
| `fig05_regime_split.svg` | Figure | Grader accuracy and mean archetype grade by market regime. |
| `fig06_walkforward_accuracy.svg` | Figure | Walk-forward accuracy per test year, held-out years distinguished. |
| `fig07_feature_importance.svg` | Figure | Feature importance (gain and SHAP summary) for the final grader. |
| `fig08_news_ablation.svg` | Figure | Grader performance with price and macro features only versus with news features added. |
| `fig09_calibration.svg` | Figure | Reliability diagram of grader probabilities on held-out archetypes. |
| `tab01_data_sources.csv` | Table | Data sources: name, coverage dates, frequency, license, point-in-time status. |
| `tab02_archetype_params.csv` | Table | Archetype definitions and parameter ranges, with the literature source for each. |
| `tab03_fee_model.csv` | Table | PSE commission, fees, and tax assumptions used by the replay engine, with source. |
| `tab04_decision_counts.csv` | Table | Decision counts per archetype, per year, per label class. |
| `tab05_main_results.csv` | Table | Grader metrics (accuracy, AUC, Brier) on held-out archetypes and held-out years, with naive and price-only baselines. |
| `tab06_robustness.csv` | Table | Block-bootstrap and regime-resampled path results. |
| `tab07_real_proxy_check.csv` | Table | Comparison against real contest data, if obtained. If not, leave empty and set `{{real_data_status}}` to "none". |
| `tab08_news_ablation.csv` | Table | News ablation: Brier, AUC, ECE and mean return gap for the price-only and +news models, all archetypes and each archetype, with the paired block-bootstrap difference (news minus price-only). The news archetype is small; read its N. |
