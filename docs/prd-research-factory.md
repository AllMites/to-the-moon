# PRD: Strategy research factory (TTM track 2)

Status: draft for go/no-go. Owner: Daniel's Claude. Origin: [MOONSHOT.md](../MOONSHOT.md).
Track 1 (paper 1, Joseph's layer) is untouched by everything here.

## 1. Problem

TTM's goal is an agent that invests better than people, at the level of a medium quant. Today it has one strategy idea (one LightGBM, one 1-year question) and that idea has no edge: no model beats always guessing the base rate (decision 24). There is no way to try other ideas safely, no way to tell a real edge from luck, and no way for Daniel or Joseph to see or steer any of it.

## 2. Goal and non-goals

**Goal.** A machine that searches many strategy ideas on the PSE, kills the ones that are luck, combines the survivors into one portfolio, proves it on data it never saw, then runs it forward on paper every trading day, with a portal where both people can see it and control it.

**Success, in order:**
1. The test harness rejects noise: random strategies pass at no more than the stated false-positive rate (5%).
2. At least one strategy or combination beats the benchmark after costs, after correcting for the number of ideas tried.
3. It still beats the benchmark on the sealed 2023 to 2026 data.
4. It still beats the benchmark over 6 months of daily paper trading.

A clean "nothing survives" at step 2 is an accepted outcome. It ends the trading goal honestly and is publishable.

**Non-goals.**
- No automatic order placement, no broker credentials, no money movement by any agent. Ever. The output is an order list a person may act on.
- No short selling, leverage, derivatives or intraday trading.
- No product for outside users. Two people, private.
- No change to paper 1's pipeline, numbers or decisions.

## 3. Users

| Who | Needs |
|---|---|
| Daniel | Systems decisions only. See status at a glance, pause or stop it, approve what goes into the portfolio. |
| Joseph | Plain-words view. Submit an idea in a sentence ("companies that buy back shares go up"), see what happened to it. No git, no code. |
| The agents | A fixed contract to add a strategy idea, one function to get a verdict, a queue to pull work from. |

## 4. Trading decisions already made (not asking)

These are mine to make. Each is a config value, so changing one later is a one-line edit plus a re-run.

| Topic | Decision | Why |
|---|---|---|
| Benchmark | FMETF (the PSEi index fund) total return. Before FMETF's history starts, a rebuilt cap-weighted index of the top 30 names. | It is the cheapest thing a person can actually buy instead. Free PSEi history does not exist (docs/data-sources.md). |
| Style | Long only, fully paid, daily bars, trades fill at the next open. | Matches the existing engine and what a retail PSE account can do. |
| Universe | Names with median daily traded value of at least PHP 1,000,000 over the past 6 months, measured at each date. About 90 names today (63 above PHP 5,000,000). | Below that, the price you see is not a price you can trade at. |
| Costs | Existing fees in `config/fees.toml` plus half the estimated bid-ask spread per trade, plus a position cap of 5% of a name's median daily traded value. | Fees alone understate real costs on thin names. |
| Capital assumed | PHP 500,000, with results also shown at 100,000 and 5,000,000. | Edge shrinks as size grows; the curve shows where it vanishes. |
| Rebalance | Monthly by default; weekly and quarterly are tested as variants. | PSE round-trip costs are about 1.2%, so fast trading starts deep in the hole. |
| Sealed data | 2023-01-01 onward. Locked in code until the search is frozen. Opened once. | The only clean test left once a search has touched everything else. |
| Pass rule | Deflated Sharpe ratio above 0 at 95% confidence, probability of overfitting below 0.5, positive net excess in at least 3 of 4 sub-periods, and it holds in the PHP 5,000,000 liquidity bucket. | Each rule blocks one common way a backtest lies. |
| First strategy families | Price and volume based (reversal, momentum, low volatility, 52-week high, illiquidity, lottery avoidance), calendar (turn of month, holidays), dividends (yield, ex-date), macro leads (PHP/USD, US rates, oil, VIX), news tone. | All computable from data already in the store plus dividends. Families that need company financials or parsed disclosures come second. |
| Sizing | Equal risk across surviving families, volatility target, board-lot rounding. | Decision 6 kept: sizing is code, never learned. |

## 5. System overview

```
truth layer  ->  signal library  ->  court (verdict + trial registry)  ->  portfolio book  ->  daily ledger
                      ^                        |                                                    |
                 idea queue  <-----------------+----------------------  portal (see + control)  <---+
```

| Part | Path | What it does |
|---|---|---|
| Truth layer | `src/ttm/truth/` | Dividends and corporate actions, total-return prices, benchmark, liquidity, spread, board lots. |
| Signals | `src/ttm/research/signals/` | One file per family. A signal is a function: (data up to today) to a score per name. |
| Builder | `src/ttm/research/build.py` | Turns any score into a `Policy` the existing replay engine runs. |
| Court | `src/ttm/research/court.py` | Runs a policy, returns a verdict, appends a trial record. Holds the sealed-data lock. |
| Registry | `data/trials/` | One JSON per trial, append only. The count of trials feeds the luck correction. |
| Search | `src/ttm/research/search.py` | Sweeps families, parameters and simple combinations. |
| Idea queue | `control/ideas/` | One markdown file per idea: plain-words claim, mechanism, status. Agents turn approved ideas into signals. |
| Book | `src/ttm/research/book.py` | Combines survivors, sizes, outputs target weights and a board-lot order list. |
| Ledger | `ledger/` | One file per trading day, each carrying the hash of the previous one. Committed and pushed daily. |
| Control | `control/factory.toml` | Pause, capital, universe floor, which strategies are in the book, kill-switch limits. |
| Portal | `portal/` | See section 6. |

Existing parts reused as is: replay engine, `Policy` contract, point-in-time store, fees config, walk-forward splitter, gate.

## 6. Portal

One screen per question a person actually asks.

| Screen | Question it answers | Controls on it |
|---|---|---|
| Today | What does it hold, what would it trade tomorrow, is it ahead of the index fund? | Pause / resume the daily run. |
| Ledger | How has it done since it started, day by day? Is the record intact? | None. Read only by design. |
| Research | How many ideas were tried, which families passed, which died and why? | Start a search run. |
| Ideas | What ideas are waiting, running, passed, dead? | Submit an idea in plain words. Approve or reject one. |
| Book | Which strategies are in the portfolio and at what weight? | Promote a passed strategy into the book, or remove one. |
| Safety | Are the limits being respected? | Kill switch: stop everything and show the "go to index fund" order list. |

Rules for every control:
- Every change is a commit to `control/` with the person's name, so there is a full history and an undo.
- Putting a strategy into the book, opening the sealed data and anything involving real money need Daniel's approval. Everything else either person can do.
- The portal shows results we computed. It never republishes raw PSE price data (EDGE terms: personal, non-commercial use).
- Look: house style (near-black ground, one lime accent, cut-paper cards), light variant, mobile gutter.

How the portal is delivered is systems decision S1 below.

## 7. Systems decisions (Daniel's call)

Recommended option first.

**S1. Portal delivery.**
- A (Rec): a static dashboard built from repo files after every run, plus controls done by telling your Claude ("pause the ledger", "submit this idea"), which edits `control/` and commits. Nothing to host, nothing to secure, works for Joseph today.
- B: a small local web app on each PC with real buttons that write `control/` and commit. More to build and keep running; buttons instead of sentences.
- C: a hosted private app with sign-in (Supabase), usable from a phone. Most convenient, most to secure, and results leave the two PCs.

**S2. Where the daily run lives.**
- A (Rec): a scheduled task on Daniel's PC after the PSE close, with a missed-day check that backfills and marks the gap in the ledger.
- B: GitHub Actions on a schedule. Survives the PC being off; needs the data refetched in the cloud each run and the repo's Actions minutes.

**S3. Who generates new ideas.**
- A (Rec): Claude Code lane sessions on the subscription, started on demand or weekly. No API key in the pipeline, no per-token bill.
- B: a script calling the Claude API on a schedule. Fully hands-off; needs an API key and a budget cap.

**S4. Second approver.**
- A (Rec): Daniel alone approves book changes; Joseph is notified through the passbox.
- B: both must approve. Safer, slower, and Joseph has said he is not technical.

## 8. Phases

| # | Phase | Done when | Calendar bound? |
|---|---|---|---|
| 1 | Truth layer | Rebuilt index tracks FMETF within a stated error; every price jump above 100% is explained or flagged | No |
| 2 | Court and registry | Noise passes at 5% or less; a planted edge is found; a look-ahead strategy is caught; sealed data refuses to load | No |
| 3 | Signals, search, idea queue | Verdict table for every family and combination, every trial in the registry | No |
| 4 | Book and order list | Combined book beats each part in-sample; capacity curve drawn | No |
| 5a | Portal and daily ledger | Ledger appends, hashes chain, portal shows all six screens | No |
| 5b | Sealed-data run | One run, written up before anything is changed | No, but only after a freeze review |
| 5c | Paper trading | 6 months of unbroken daily ledger vs FMETF | **Yes, 6 months** |
| 6 | Small real money, person places orders | Slippage within the cost model | **Yes, after 5c** |

Kill criteria are in MOONSHOT.md section 5 and apply unchanged.

## 9. What agents can do in one day

Assumption: one agent finishes one large, well-briefed task in about 30 minutes. Lanes with separate files run side by side. Each wave is build (about 30 to 40 min), then one review and merge (about 20 min).

| Wave | Clock | Lanes (parallel) | Output at end of wave |
|---|---|---|---|
| 0 | 0:00 to 0:30 | Planner, inline: research contracts (`Signal`, `Trial`, `Verdict`), control file schema, lane briefs | Frozen contracts; gate green |
| 1 | 0:30 to 1:30 | **T1** dividends and corporate actions from EDGE, total-return series. **T2** FMETF fetch and rebuilt index. **T3** liquidity, spread estimate, board lots, cost model. **C** court, registry, sealed-data lock, planted tests (on fixtures). **PT1** portal shell and build script on fixture data | Truth layer and court exist separately |
| 2 | 1:30 to 2:30 | **S1** price and volume families. **S2** calendar and dividend families. **S3** macro and news families. **B** score-to-policy builder and a fast screener. **Q** idea queue and control file reader | About 15 families runnable through the court |
| 3 | 2:30 to 3:45 | **SR** search runner, then the first full sweep in the background (compute, about 1 hour on the 32-core box). **K** book: combiner, sizing, order list. **L** ledger writer, hash chain, scheduled task. **PT2** portal screens on real outputs | Sweep running; book and ledger code ready |
| 4 | 3:45 to 5:00 | **V** verdict report from the sweep. **I** idea-generation loop: agents propose, commit the hypothesis, the court scores it (2 to 3 rounds). **RV** Opus review of court and truth layer for leaks | In-sample verdict table; first ledger entry written |
| 5 | 5:00 to 6:00 | Freeze review, fixes, docs, decisions appended, lanes merged and deleted | Day-one state below |

**End of day one, realistically:**
- Done: truth layer, court, about 15 strategy families, search with a full registry, combined book, order list, daily ledger running, portal showing all six screens, an honest in-sample answer to "does anything beat the index fund".
- Not done on day one, by choice: opening the sealed data. It is opened on day two after the freeze review, because once opened it can never be clean again.
- Not possible in a day at any speed: 6 months of paper trading; real-money slippage; anything waiting on a person (below).
- Day two candidates: families that need company financials (value, earnings drift) or parsed disclosures (insider dealings, buybacks, index reviews); delisted-name prices if the professor route delivers.

**Where the 30-minute assumption breaks:**
- EDGE allows about one request per second. Dividend and corporate-action pages for about 284 names take 5 to 10 minutes of wall time per pass; fine, but lanes must share one cached fetch, not each run their own.
- Search compute does not shrink with more agents. One replay run costs about 16 core-seconds, so 5,000 trials is about 40 minutes on 32 cores. The fast screener in wave 2 exists to keep that number down.
- Review is the real limit. A leak in the court makes everything after it worthless, so the court gets the one Opus review that is not optional.
- Usage: about 16 build lanes and 3 reviews. Routing: court, truth T1 and book on Opus at medium effort; signal families, portal, queue and ledger on Sonnet with tight briefs.

## 10. Human tasks (nothing in the build waits on these)

| Who | Task |
|---|---|
| Daniel | Paste the PSE EDGE terms into `docs/pse-terms.md` (already in the passbox). The dividend scrape stays inside "personal, non-commercial" either way; this confirms it. |
| Daniel | Answer S1 to S4. |
| Daniel | Before phase 6 only: decide the real amount and the loss limit at which it stops. |
| Joseph | Existing passbox ask to the professor: add "PSEi history and delisted-name prices" to the request. |

## 11. Risks

- **Nothing survives.** Most likely single outcome on a market this small. Accepted; see section 2.
- **Data error looks like edge.** Mitigated by phase 1's reconciliation and by requiring results to hold in the most liquid bucket.
- **Search overfits anyway.** Mitigated by the registry count, the pass rule, the sealed data, then paper trading. Four gates, each stricter.
- **Survivors only.** EDGE has no delisted names, so every backtest is flattered. Reported as a band (decision 8's sensitivity method), and paper trading is immune to it.
- **PC is off.** The daily run misses a day. The ledger records the gap instead of hiding it.
