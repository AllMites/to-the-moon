# MOONSHOT: a strategy research factory for the PSE

Status: proposal. No phase started. Not committed.

## 1. Target

X = "an agent that actually trades and invests better than people or archetypes, at medium-quant level".

Today TTM has exactly one strategy idea: a single LightGBM that predicts "will this name beat the equal-weight index over 1y", with Kelly sizing on top. That idea is the ugliest accepted part of the stack, because everything else (engine, fees, point-in-time data, walk-forward, grader) was built to serve it, and it does not work:

- **No edge.** On 139,754 labeled test rows, no model beats predicting the constant base rate: Brier 0.1995 constant vs 0.2023 best model (`docs/model-calibration.md`, decision 24). Calibration hurts out of sample; hyperparameters jump fold to fold. That is the fingerprint of noise.
- **Wrong question.** "Beat archetypes" is a low bar: the archetypes are deliberately biased (disposition seller, momentum chaser). A medium quant is judged against the cheapest alternative a person can actually buy, the PSEi index fund (FMETF), net of fees, risk-adjusted.
- **Wrong target shape.** One 1y binary label per name per day, heavily overlapping, about 16 effective regimes. Quants do not search for one model; they search many small, mechanistic signals (cross-sectional, short horizon, event-driven) and combine the survivors.
- **The data cannot yet tell good from bad.** Prices are unadjusted; any move beyond the PSE +-50% limit is cut into a new symbol (decision 21), dividends are absent, so value, yield and long-horizon signals are biased. No PSEi in the store, so the benchmark is a daily-rebalanced equal weight that grew 4.7x in 2010 on split artifacts (`docs/real-run-1.md`). No delisted names. No liquidity or spread model beyond a 5,000 PHP floor.
- **No search discipline.** Nothing counts how many ideas were tried. On a market this small, trying 200 variants and keeping the best Sharpe will "find" a strategy every time.

What is good and stays: the replay engine (`src/ttm/engine/replay.py`), the `Policy` contract (`src/ttm/contracts.py`), point-in-time `as_of` bars, fees in `config/fees.toml`, walk-forward with purge and embargo, the habit of reporting nulls honestly.

## 2. The moonshot

Replace "one model asked one question" with **a strategy research factory**: a trial registry and a hostile evaluation court that every idea must pass, fed by a hypothesis engine (a library of about 25 published anomaly families adapted to the PSE, a combinatorial search over their parameters and combinations, and an LLM research agent that proposes new hypotheses with a written mechanism), all sitting on a rebuilt truth layer (total-return adjusted prices, real PSEi and FMETF benchmark, liquidity, board lots, spreads). Survivors are combined into one portfolio, tested once on a sealed 2023-2026 vault, then run forward as a public, hash-chained paper ledger for 6+ months before a single peso is risked. The agent's job becomes "find, prove and run strategies that beat FMETF net of costs", and the archetype grader becomes one consumer of that machine instead of the point of it.

## 3. Why it was never suggested

Three cost assumptions:
1. "A strategy search needs a quant team." Implementing 25 anomaly families, a deflated-Sharpe court and a combinatorial search is weeks of lane work for agents, not a year of a team.
2. "Data cleaning is a human chore, so live with unadjusted prices and state the limit." Rebuilding a corporate-action table from PSE EDGE disclosures is tedious, which is exactly why an agent should do it.
3. "Paper 1 scoped it out." Decision 3 and 24 made the null the contribution for paper 1. That was right for the paper. It is wrong for the stated goal of an agent that trades. This moonshot does not overturn any decision; it adds a second track. Decision 6 (sizing is code, not learned) and 7 (walk-forward, purge, embargo) are kept and extended.

## 4. Phases

Each phase leaves the paper pipeline untouched and green (`gates/run.sh`). New code lives in `src/ttm/research/` and `src/ttm/truth/`; nothing in paper 1 imports it.

### Phase 1: Truth layer
- **Goal:** prices and benchmark good enough that a 5% annual edge is distinguishable from data error.
- **Deliverable:** `src/ttm/truth/`: corporate-action table (splits, reverse splits, stock dividends, cash dividends, ticker reuse) built from PSE EDGE disclosures plus break detection; total-return adjusted series alongside the raw ones; PSEi index levels and FMETF NAV/price as benchmark; per-name liquidity (median daily traded value, zero-volume share), board-lot table, a spread proxy (high-low estimator) feeding a cost model in `config/fees.toml`; delisted names where obtainable.
- **Verify:** rebuilt cap-weighted PSEi from constituents tracks the published PSEi within a stated error; FMETF total return reconciles with its published NAV; the 17 >+100% days in real-run-1 are each explained by an action in the table or flagged; every break in decision 21 either becomes an adjustment or stays a cut with a reason.
- **Shippable:** raw series and decision 21 still used by paper 1. Adjusted series is opt-in.
- **Rollback:** delete `src/ttm/truth/` and the new parquet files.

### Phase 2: The court (evaluation harness and trial registry)
- **Goal:** a single function that takes any `Policy` and returns a verdict nobody can game, including us.
- **Deliverable:** `src/ttm/research/court.py` and an append-only `data/trials.parquet`. Every strategy config ever run is logged (hash of code and params, dates used, metrics). Verdict uses: net-of-cost returns from the existing replay engine with the phase 1 cost model and a capacity cap (position <= k% of median daily traded value); excess vs FMETF; Sharpe, drawdown, turnover; **deflated Sharpe ratio** using the registry's trial count; **probability of backtest overfitting** via combinatorially symmetric cross-validation; block-bootstrap confidence intervals; stability across sub-periods and liquidity buckets. A sealed vault: 2023-01-01 onward is not loadable by the court until phase 5 (enforced in code, not by promise).
- **Verify:** a test suite of planted strategies. Pure-noise random strategies (thousands) must pass at no more than the stated false-positive rate. A strategy given a planted alpha (synthetic future leak of known size, in fixtures only) must be found at the expected power. A look-ahead strategy run on real data must be caught by the as_of guard.
- **Shippable:** paper 1 untouched. The court can already re-grade the five archetypes and the current model against FMETF, which is a useful paper-2 table on its own.
- **Rollback:** delete the module; the registry is a data file.

### Phase 3: Hypothesis engine and search
- **Goal:** generate many honest candidate strategies and let the court kill most of them.
- **Deliverable:** `src/ttm/research/signals/`: about 25 parameterized signal families as cross-sectional scores, each with a cited mechanism and a short note on why it might or might not survive on the PSE. Starting set, all to be checked against the literature before citing: short-term reversal, 12-2 momentum, low volatility / low beta, value (earnings and book yield, once fundamentals exist), dividend yield, size, illiquidity premium, turn-of-month and holiday seasonality, ex-dividend price behavior, index inclusion and exclusion around PSEi reviews, post-earnings drift, director and insider dealings, block sales, foreign net buying (if PSE publishes it), share buybacks, rights offerings, 52-week-high proximity, max-return lottery avoidance, cross-asset leads (PHP/USD, US yields, oil), news tone (existing GDELT features). A portfolio builder turns any score into a long-only Policy (top bucket, liquidity filter, rebalance cadence, turnover band). A search runner sweeps families x params x cadences x liquidity filters, plus simple combinations (rank averages of 2-3 families), every run logged in the registry. An LLM research loop proposes new hypotheses as code plus a written mechanism, the court scores them, and failures stay in the registry so they count toward deflation.
- **Verify:** registry shows every trial; the reported winners are the ones with positive deflated Sharpe and PBO below 0.5 across sub-periods, liquidity buckets and both halves of the in-sample window; each winner has a mechanism note written before its result was seen (the agent commits the hypothesis file before running it).
- **Shippable:** a ranked table of families with honest verdicts, which is publishable whether or not anything survives.
- **Rollback:** registry stays (it is the evidence); signals are deletable.

### Phase 4: Portfolio and execution layer
- **Goal:** turn survivors into one investable, capacity-aware book.
- **Deliverable:** combiner (equal risk across surviving families, or a shrunk mean-variance on their return streams, chosen in-sample), volatility target, per-name capacity cap, turnover and cost penalty, board-lot rounding, cash buffer. This replaces Kelly-on-p for this track (decision 6 holds: sizing stays code). Output is a daily target-weight file plus an order list in board lots for a stated capital size (start at a figure Daniel sets).
- **Verify:** the court on the combined book beats each component on deflated Sharpe in-sample; capacity curve (net Sharpe vs capital) shows where the edge disappears.
- **Shippable:** the book runs in the replay engine like any archetype.
- **Rollback:** fall back to the best single family.

### Phase 5: Vault, then forward paper ledger
- **Goal:** the only two tests that count: data never touched, and the future.
- **Deliverable:** one vault run on 2023-01-01 to today, results written to `docs/` before anyone looks at alternatives. Then a scheduled daily job: after close, compute targets with data as_of that day, append them to `ledger/` with a hash of the previous entry, commit and push. Fills are marked at the next open with the cost model. Weekly report vs FMETF.
- **Verify:** vault net excess vs FMETF and deflated Sharpe within the in-sample confidence band; ledger runs at least 6 months with no missed days, no edits (hash chain checks), drift between ledger and a replay of the same days is zero.
- **Shippable:** paper 2 (or a Substack series) regardless of outcome: "we searched N strategies on the PSE honestly; here is what survived and how it did live".
- **Rollback:** stop the job; the ledger is history, never deleted.

### Phase 6: Small real money, human in the loop
- **Goal:** find out whether paper results survive real fills.
- **Deliverable:** the agent produces the order list; Daniel places the orders at his own broker and records fills; the agent reconciles slippage vs the cost model. Pre-written kill switch: drawdown limit, tracking-gap limit vs the paper ledger, and a review every quarter. The agent never places orders, holds credentials or moves money; it computes, checks and reports.
- **Verify:** realized slippage within the phase 1 cost model's band; live vs ledger gap explained trade by trade.
- **Shippable:** at any point the book can go back to FMETF.
- **Rollback:** sell to cash or FMETF; one human action.

## 5. Risks and kill criteria

| When | Result that says stop | What then |
|---|---|---|
| Phase 1 | Cannot reconcile a rebuilt PSEi to within a few percent a year, or corporate actions for most of the top 100 names are unrecoverable | Restrict universe to names that reconcile; if under about 40 names, the factory is not worth running. Stay with paper 1. |
| Phase 2 | Noise strategies pass the court above the stated false-positive rate | Fix the court before any search. Never search with a leaky court. |
| Phase 3 | No family has positive deflated Sharpe vs FMETF net of costs at the chosen capacity | Stop the trading goal. Publish the honest null across N trials (that is itself new for the PSE). |
| Phase 3 | Survivors exist only in the lowest-liquidity bucket | Edge is real but not tradable at useful size; report capacity, do not proceed past paper ledger. |
| Phase 5 | Vault Sharpe below half the in-sample Sharpe, or below FMETF net | Stop. The search overfit. |
| Phase 5 | 6 months of ledger underperform FMETF by more than the in-sample tracking error predicts | Stop or extend to 12 months; no real money. |
| Phase 6 | Slippage eats more than half the paper edge, or kill switch trips | Back to FMETF. |

Standing risks:
- **Small market.** About 280 names, many thin. Capacity may cap the edge at personal size; that is fine for the goal, but the capacity curve must be shown.
- **Regime count.** 2009-2026 is few regimes; a strategy can pass and still be one regime's luck. Sub-period stability is a hard gate, not a footnote.
- **Data licensing.** PSE EDGE terms are an open passbox task; corporate-action scraping waits on it.
- **The LLM proposer.** It knows published anomalies, which is the point, but it can also leak hindsight ("PSE miners rallied in 2021"). Every proposal is a rule over data, committed before its test, and the vault stays sealed until phase 5.
- **Advice boundary.** This is Daniel's own research tool. The agent produces signals and evidence; it does not place trades or give personal investment advice, and the human decides what money goes in.

## 6. Runners-up

- **Event-study engine on PSE EDGE disclosures.** Parse every disclosure (insider dealings, block sales, dividends, buybacks, rights) into typed events and measure abnormal returns per type. Narrower than the factory, very PSE-specific, and it becomes one signal family inside phase 3 if the factory goes ahead.
- **Learn from real winners.** Get Investagrams or PSE Academy trade logs (existing passbox route) and mine what consistently profitable humans do differently. Highest novelty, but blocked on a data agreement and contest behavior is not real-money behavior.
- **Jev feature autoresearch.** Run TypeSafe's question-discovery loop over PH news to build richer news features. Depends on waitlist access, and decision 5 already keeps it out of headline results because its training cutoff is unknown.
