# Grading Synthetic Investor Archetypes Against a Transparent Point-in-Time Model on the Philippine Stock Exchange

{{authors}}, {{affiliation}}

## Abstract

We ask whether a transparent, non-language-model reference model that sees only information available at the decision date can separate good from bad investment decisions on the Philippine Stock Exchange (PSE). We build a replay engine that steps through daily PSE data from {{replay_start}} to {{replay_end}} with PSE commission, fees, and tax, and run {{n_archetypes}} synthetic investor archetypes with varied parameters, producing {{n_decisions}} labeled decisions at 1 year and 10 year horizons. A gradient-boosted tree trained walk-forward on information-at-date features grades each decision. On held-out archetypes and held-out years the grader reaches {{main_metric_name}} of {{main_metric_value}} against {{baseline_metric_value}} for a naive baseline. Adding news features changes this metric by {{news_delta}}. Results differ by market regime ({{regime_summary}}). The study uses synthetic agents only and makes no causal claim about real investors. We discuss limits of small sample size, regime dependence, and circularity between archetypes and grader.

## 1. Problem

Retail and professional investors make decisions under news flow, and later outcomes are often used to judge them. Hindsight grading mixes skill with luck and uses information the investor did not have. We ask a narrower question: can a transparent model, using only what was knowable at the decision date, tell good decisions from bad ones.

Related work covers pieces of this. Gradient-boosted trees on news sentiment predict macro targets with interpretability tools [@zhang2025macro], but a large headline study finds no consistently exploitable edge from sentiment [@jrfm2025sentiment]. For the Philippines, existing work predicts index direction from GDELT tone or in student theses [@aim2019gdelt; @espiritu_gdelt; @dlsu_index_forecast; @dlsu_eight_indices] and surveys retail behavior [@dlsu2024survey; @dlsu2017disposition]. The closest work predicts what human fund managers will trade, not whether the trade was good, and covers direction only [@cohen2025mimicking]. The baseline result that active individual investors underperform comes from US brokerage data [@barber2000trading]. LLM-based grading of advisors against counterfactuals exists [@shijianbench; @mila_investor_simulators], and point-in-time concerns argue against language models trained past the test dates [@lookaheadbench]. Regret framings motivate counterfactual comparison [@blanchett_regret; @arxiv2601_17021]. Simulation-game data is an accepted source in behavioral finance [@jse_investment_challenge; @saxo_two_index_game; @uclouvain_limit_order], so our novelty claim rests on the Philippine setting, point-in-time construction, and model-based grading, not on the data source itself.

We contribute: (1) a replay engine for PSE data with realistic fees; (2) a set of synthetic archetypes with parameters tied to the bias literature; (3) a walk-forward grader with held-out archetypes and years; (4) results by horizon and regime; and (5) {{release_statement}}.

## 2. Data

**Prices and macro.** We use daily PSE index and stock prices for {{n_stocks}} stocks from {{price_start}} to {{price_end}}, sourced from {{price_source}}, and macro series {{macro_series}}. Corporate-action handling follows {{corp_action_method}}. See `tab01_data_sources.csv`.

**News.** The point-in-time corpus contains {{n_articles}} articles with verified publication dates from {{news_start}} to {{news_end}}, drawn from {{news_sources}}. An article enters the feature set only on or after its publication timestamp. Coverage before {{news_coverage_gap_year}} is {{news_coverage_note}}.

**Fees and tax.** The replay engine applies PSE commission, fees, and tax as listed in `tab03_fee_model.csv`, taken from {{fee_source}}.

**Decisions.** Synthetic archetypes generate (state, decision, outcome) rows. Decision counts by archetype and year are in `tab04_decision_counts.csv`. A decision is a buy, sell, or hold with a size in {{size_grid}}. Labels are assigned at 1 year and 10 year horizons using {{label_definition}}.

**Real proxy data.** Real contest or simulator trade logs are {{real_data_status}}.

## 3. Model and grader

**Archetypes.** Each archetype is a rule set with parameters drawn from ranges in `tab02_archetype_params.csv`: {{archetype_list}}. Parameters are calibrated from {{calibration_sources}}.

**Replay.** The engine steps through each trading day and passes the archetype only information dated on or before that day. It is long-only, uses daily bars, and runs archetypes across start dates and parameter draws.

**Features.** Information-at-date features include {{price_features}}, {{macro_features}}, and {{news_features}}.

**Grader.** A gradient-boosted tree {{gbdt_library}} with {{hyperparameters}} predicts the label of each decision. We avoid language models so that no pretraining data postdates the test dates.

**Validation.** We train walk-forward only. We hold out whole archetypes ({{heldout_archetypes}}) and whole years ({{heldout_years}}) because a model trained on archetype decisions can otherwise learn the generator. Robustness uses block-bootstrapped and regime-resampled price paths, which remove the news link and so test only the price and macro features.

## 4. Results

**Main result.** On held-out archetypes and years the grader reaches {{main_metric_name}} of {{main_metric_value}} (95 percent interval {{main_metric_ci}}), against {{baseline_metric_value}} for the naive baseline and {{price_only_metric_value}} for the price-only model (`tab05_main_results.csv`, `fig06_walkforward_accuracy.svg`).

**Archetypes.** Mean grade by archetype is shown in `fig03_grade_by_archetype.svg`. The best archetype is {{best_archetype}} with {{best_archetype_grade}}, the worst is {{worst_archetype}} with {{worst_archetype_grade}}.

**Horizon.** The share of decisions whose grade differs between 1 year and 10 years is {{horizon_flip_share}} (`fig04_grade_by_horizon.svg`).

**News.** Adding news features changes {{main_metric_name}} by {{news_delta}} (`fig08_news_ablation.svg`). {{news_interpretation}}

**Regimes.** Results by regime are in `fig05_regime_split.svg`. {{regime_summary}}

**Feature importance and calibration.** See `fig07_feature_importance.svg` and `fig09_calibration.svg`. The top features are {{top_features}}. Calibration error is {{calibration_error}}.

**Robustness.** Block-bootstrap and regime-resampled results are in `tab06_robustness.csv`: {{robustness_summary}}.

**Real proxy check.** {{real_proxy_result}}

## 5. Limits

- Small sample. The effective number of independent market episodes is {{n_regimes}}, far fewer than the {{n_decisions}} decisions, so intervals understate uncertainty across regimes.
- Regime dependence. Grades and grader accuracy vary by regime ({{regime_summary}}), and the 10 year labels rest on {{n_ten_year_windows}} non-overlapping windows.
- Circularity. A grader trained on archetype decisions can learn the archetype generator. Held-out archetypes and years reduce but do not remove this.
- Synthetic agents. Archetypes are stylized and do not show how real Filipino investors behave. Any real contest data would reflect contest incentives, not retail behavior.
- News signal. Prior work finds little exploitable edge in news sentiment [@jrfm2025sentiment]. A null news effect here ({{news_delta}}) is a result, not a failure.
- No causal claim. The grader describes association between information at date and later outcome.
- Reference verification. Cited works were read at abstract level only. See notes in `refs.bib`.

## 6. Philippine contribution

To our knowledge no open dataset pairs PSE point-in-time news, prices, and labeled decisions. We {{release_statement}}. The release contains {{release_contents}} under {{release_license}}. Extension to real simulator or contest participants depends on a data-sharing agreement with an organizer and an ethics review ({{ethics_status}}).

## References

Bibliography in `paper/refs.bib`.
