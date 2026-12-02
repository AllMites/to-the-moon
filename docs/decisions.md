# Decisions

Record the rule and the why. Newest last.

1. **Python 3.11 + uv + polars + LightGBM.** Daily bars, long-only, small data: a hand-written loop beats a backtest framework (feasibility doc section 10).
2. **Own replay engine, no third-party contest sites.** Legal, time-lapsable, point-in-time by construction.
3. **Paper 1 = synthetic archetypes only.** Real contest data is paper 2, needs a data-sharing agreement via BSP professors.
4. **Fees and tax in `config/fees.toml`, never hardcoded.** Current PSE rates must be confirmed with the professors (HUMAN.md task 1).
5. **News features classical by default.** TypeSafe Jev is an optional adapter, off unless access arrives; its training cutoff is unknown so it is excluded from the headline result.
6. **Sizing is code (fractional Kelly or vol target) on top of model probability, not learned.**
7. **Walk-forward with purge and embargo only. Hold out whole archetypes and whole years.**
8. **Delisted names included.** Survivorship bias is a stated risk.
9. **Data source flag (open):** free PSE history with delisted names is not confirmed. Lane D reports what exists (PSE EDGE exports, yfinance `.PS`, other) and what is missing; if delisted data is unobtainable, paper states the bias and bounds it.
10. **Policies are single-use.** Policy has state and no reset; the runner builds a fresh instance per run. No contract change.
11. **All timestamps are UTC, tz-aware.** News and any as_of comparison use UTC; Manila-time inputs are converted at the edge.
12. **No-trade band.** Engine ignores orders smaller than a configurable minimum value (`min_order_value` in `config/fees.toml`) so tiny top-ups do not burn the minimum commission.
13. **Fetch failures are loud.** A failed symbol or macro series raises or is reported in a returned summary; a run never looks complete when data is missing.
14. **Bar corrections:** `load_bars` returns the latest revision for `as_of`; original-revision replay is out of scope for paper 1 and stated as a limit.
15. **Data window:** real prices start 2009-08. Paper 1 uses 2009-2025; 10y labels only for starts through about 2015. Pre-2009, PSEi and delisted prices are an open request to the BSP professor (passbox).
16. **Label fees scale with traded PHP notional; benchmark is fee-free** (a passive index is the reference; stated in the paper).
17. **News coverage starts 2015-02-19** (GDELT 2). Before that news features are null, not zero. News-reactor signal is `news_tone_7 / 10`.
18. **Executed vs skipped decisions:** runs table gets an `executed` flag; the model and grader use executed decisions only. Skipped sub-minimum orders are kept for audit but not labeled as decisions.
19. **Stop-trading without delisting:** treated as exit at last close with a warning row in the run log.
20. **Paper 1 headline horizon is 1y.** The 10y walk-forward is infeasible on 2009-2026 data: 10y labels exist only for decision years through ~2016 and 10y models can only be trained from ~2020, so no honest out-of-sample 10y grading exists. 10y is reported as a limit and as the reason for the extended-data request (passbox), not as a result.
21. **Corporate-action breaks are treated as delistings.** Free prices are unadjusted; any daily move beyond the PSE +-50% limit marks a break: the series is cut there, the old segment liquidates at its last price and the new segment is a new symbol. No fake returns across splits, reverse splits or reused tickers.
22. **Model acts on edge over base rate, not a fixed 0.6.** Sizing uses p minus the training base rate of outperformance. Grader compares like with like (per-name target weights normalized to the archetype's gross exposure that day).
23. **Archetype order sizes respect the 5,000 PHP minimum** and rebalance only when drift exceeds a tolerance band, so micro top-ups do not dominate fees.
24. **Weak or null model signal is a reportable result.** On real 2011-2025 folds no model beats always predicting the base rate (Brier 0.1995 vs 0.2023 best, see docs/model-calibration.md). Hyperparameters and calibration are chosen on inner validation only; `auto` calibration stays the default even though `none` scored best on test folds. The contribution is the grading framework and the honest null.
25. **News store is a daily sample** (pre-open GKG slots, rule in docs/news-coverage.md), not the full firehose; news results are labeled as such.
26. **News cutoff for features is 08:00 UTC on the decision day** (after the PSE close at ~07:00 UTC, before the next open): the slots 00:00 UTC of D and D-1 12:00/18:00 enter. The 12:00 and 18:00 UTC slots of D never do. Orders execute at the next open, so no look-ahead. The paper states this rule, not "pre-open".
27. **Label mismatch is a stated limit.** The model trains on fee-free excess-return labels; the grade uses labels that include the archetype's own fees. Brier/AUC compare against a slightly different target than the one fitted.
28. **Track 2 = strategy research factory** (docs/prd-research-factory.md). Paper 1's pipeline, numbers and decisions are not touched by it; new code lives in `src/ttm/truth/` and `src/ttm/research/`.
29. **Track 2 is judged against FMETF net of costs, not against archetypes.** The index fund is the cheapest real alternative; a strategy counts only if it passes the luck correction for the number of ideas tried.
30. **No agent places orders, holds broker credentials or moves money.** Output is an order list a person may act on.
31. **Portal is a static dashboard; controls are `control/` files edited through each person's Claude.** Every control change is a commit. Daniel alone approves book changes.
32. **The daily paper ledger runs on GitHub Actions** with the data store in the Actions cache; raw PSE data never enters the repo. Daniel's PC is the fallback.
33. **Data from 2023-01-01 on is sealed for track 2** and locked in code until the search is frozen; it is opened once.
34. **Track 2 research window is 2011-01-03 to 2022-12-29.** The EDGE price history is sparse before 2011 (61 trading days in 2009, 146 in 2010, gaps up to 59 days), so daily returns there span several market days. This also affects paper 1's 2009-2010 rows; flagged for Joseph, not changed.
35. **Benchmark = FMETF from 2013-12-02 (EDGE lists it as AETF), a liquidity-weighted top-30 proxy before that.** The proxy tracks FMETF with 9.1% annual tracking error over 2013-2022, so 2011-2013 results are reported separately from 2014-2022.
36. **Trading costs include half the estimated bid-ask spread** (Abdi-Ranaldo estimate, data up to the day). Median round trip is about 2.1% for names above PHP 5,000,000 a day, not the 1.2% first assumed. The board-lot and tick table in `config/pse_lots.toml` is unverified.
37. **Track 2 research and sealed-data returns are price returns, not total returns.** PSE EDGE serves only about the last 12 months of dividends and corporate actions, so history before late 2025 cannot be adjusted (47 of 48 price breaks stay cut as in decision 21). The index fund's price likely includes reinvested dividends (unverified), so strategies are handicapped by roughly the dividend yield: results err on the side of rejecting. Dividend-based signal families are not searched until a dividend history exists. The daily ledger applies actions to paper holdings from now on, so the record accumulates.
38. **Search-level overfitting veto.** A search whose probability of backtest overfitting (PBO, all its trials) is 0.5 or more, or cannot be computed, has no survivors, whatever single trials pass. Per-family PBO is reported, not used as a gate.
39. **Search 1 plan is fixed before running:** 30 single signals at rebalance 21 and 63 trading days (timing families at one cadence each) plus 91 two-family rank blends, 149 trials, run once on price returns (decision 37).
40. **Search 2 is fixed before running: fewer trades.** Search 1 found 0 of 149 survivors with PBO 0.01: costs (median 5.6 book turns a year at about 2.5% a round trip) explain most of the shortfall. Search 2 = the 28 non-timing single variants at rebalance 126 and 252 trading days, 56 trials (the code committed before the run; the first draft of this line said 26 and 52, an arithmetic slip), same court, added to the same registry so the luck correction counts all 205.
41. **Portal gets real buttons through GitHub issues (replaces the controls part of 31).** A button opens a pre-filled issue; a GitHub job checks the author, applies the change to `control/` with `control.set_value`, commits, comments and closes the issue. Book changes, opening the sealed data and real money accept only Daniel (AllMites) as author. Sentences to Claude keep working. Hosting is open: GitHub Pages is public even from a private repo (unless GitHub Enterprise); Cloudflare Pages behind Cloudflare Access is the private option.
42. **The repo goes private** (Daniel's choice): trial results, the paper strategy and ledger order values are not for the public, and PSE EDGE data is for personal, non-commercial use.
43. **Portal is published to Cloudflare behind Cloudflare Access** (Daniel's choice): a Worker serving only `portal/index.html`, email one-time-code sign-in for Daniel and Joseph. Deploys are off until the repo variable `PORTAL_DEPLOY` is set to `on` after the lock exists (`docs/portal-hosting.md`). Cloudflare Pages project creation now routes to Workers static assets, so a Worker is used.

