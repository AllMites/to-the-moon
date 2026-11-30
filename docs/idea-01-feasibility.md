# Idea 01: News-conditioned market decision model, graded against human decisions

Log: Daniel x Joseph. Status: feasibility done 2026-11-30, no build yet.
Caveat: prior-art search was web-search level (summaries, abstracts). Papers not read in full. Treat "not found" as "not found in about 12 queries", not "does not exist".

## 1. Idea in one paragraph
Collect point-in-time history of what happened (news, macro, market state), mostly Philippines (PSE) plus global. Train a non-LLM analytical decision model (boosted trees, or TypeSafe System One "Jev" for the news-to-features step) to output buy / sell / hold and how much. Then take a dataset of retrospective human decisions ("in 2005, person bought X when the market looked like Y"), grade each at 1y and 10y, and compare the model's decision at that same moment.

## 2. Verdict
| Question | Answer |
|---|---|
| Feasible? | Model side: yes. Human-decision dataset: the blocker. Full PH version is not feasible with public data alone. |
| Novel? | Pieces exist. The exact combination (PH, news-conditioned, decision-quality grading of humans, sizing) not found. Medium novelty, framing matters. |
| Duplicate work? | Yes for "boosted tree on news sentiment predicts returns" and for "ML predicts fund manager trades". Do not build those again. |
| Gap | A point-in-time, PH-centric news + market corpus, a decision-quality grader that scores a human decision against what was knowable then, and a human-decision dataset. |

## 3. Prior art (what already exists)
| Piece | Existing work | Overlap with us |
|---|---|---|
| GBDT on news sentiment, macro targets | [Zhang, Interpretable ML for Macro Alpha (arXiv 2505.16136)](https://arxiv.org/html/2505.16136v1): XGBoost on global news sentiment, FX and Treasury futures, SHAP | High on the model. No human comparison, no PH. |
| Sentiment may carry no edge | [MDPI JRFM 18(8):412](https://www.mdpi.com/article/10.3390/jrfm18080412): ~1.86M headlines, FinBERT/returns/implied vol, no consistently exploitable edge | Warning. News signal may be near zero. |
| PH news to PSEi | [GDELT-based PSEi study (AIM)](https://asite.aim.edu/?p=5115), [project writeup](https://nkespiritu.github.io/projects/gdelt): GBM/XGBoost on GDELT tone and Goldstein, 2016-2019, vs naive baseline | High on PH data. Index-level, 3 years, no decisions. |
| PSE ML forecasting theses | DLSU [index forecasting](https://animorepository.dlsu.edu.ph/etd_bachelors/2883), [8 PSE indices](https://animorepository.dlsu.edu.ph/etd_bachelors/9035) | Direction prediction only. Low rigor. |
| ML predicts human manager trades | [Cohen, Lu, Nguyen, Mimicking Finance (NBER w34849)](https://www.nber.org/papers/w34849): LSTM predicts 71% of fund trade directions, 1,706 funds, 1990-2023. Less predictable managers outperform. | Closest. It predicts the human, it does not say what was right. Direction only, no sizing, no news, US. |
| Human investor performance | [Barber and Odean 2000](https://faculty.haas.berkeley.edu/odean/papers/returns/Returns.html): heavy traders earn 11.4% vs market 17.9% | Baseline "humans do badly" result. Brokerage data, US 1991-96. |
| PH investor behavior | [DLSU 2024, 250 Filipino retail investors survey](https://animorepository.dlsu.edu.ph/faculty_research/12596), [DLSU disposition effect paper](https://www.dlsu.edu.ph/wp-content/uploads/pdf/conferences/research-congress-proceedings/2017/EBM/EBM-I-012.pdf) | Survey and small. No account-level PSE data found. |
| Counterfactual grading of advisors | [ShiJianBench (arXiv 2608.01204)](https://arxiv.org/pdf/2608.01204), [MILA investor simulators (arXiv 2609.15727)](https://arxiv.org/pdf/2609.15727) | Close in spirit (grade decisions vs counterfactuals) but LLM/simulator based. |
| Lookahead bias | [Look-Ahead-Bench (arXiv 2601.13770)](https://arxiv.org/abs/2601.13770v1), point-in-time LLMs | Relevant to why we must NOT use an LLM trained past the test dates. |
| Regret framing | Berry and Fogel 2006 (counterfactuals shape regret; seen via search summary, no link), [Blanchett regret-aware allocation](https://www.ebsco.com/articles/social-sciences-and-humanities/83c36f0b-51a4-5e12-acdb-77ff7be30fe4/regret-and-optimal-portfolio-allocations), [arXiv 2601.17021](https://arxiv.org/html/2601.17021) | Concept only. |
| GBDT on temporal tabular trading | [arXiv 2301.00790](https://arxiv.org/pdf/2301.00790v4.pdf) | Pipeline template. |

## 4. Where the real gap is
1. No public PH account-level or order-level human trade data found. Everything PH is survey, index-level, or student thesis.
2. Nobody found grading human decisions against what was knowable at the time (point-in-time news) with a non-LLM model as the reference.
3. Sizing ("how much") is almost absent. Mimicking Finance does direction only.
4. A clean PH news corpus with real publication dates before ~2015 is not a solved thing (see risks).

## 5. Feasibility, hard parts first
- **Human decision data (blocker).** Options, best first:
  1. Synthetic archetype investors (momentum chaser, disposition-effect seller, DCA, buy-and-hold, news-reactor) with parameters taken from the published bias literature. Fully controllable, PH-ready, answers "does the model beat a typical behavioral policy". Weak claim: not real people.
  2. Real proxy: US 13F / mutual fund holdings (the Mimicking Finance setting), Barber-Odean-style public datasets, SEC Form 4. Real humans, wrong country.
  3. PH proxy: PSE EDGE director dealings and fund holding reports. A bulk free export was not found (Pesobility mirrors recent filings; Directors Deals sells it). Needs manual scrape check and PSE terms check.
  4. Primary data: survey or logged decisions from Filipino investors (the DLSU route). Slow, small, but novel.
- **Labels.** Outcome is not decision quality. Grade ex-ante: excess return vs PSEi (or risk-free) at 1y/10y, risk-adjusted, after PSE fees and tax, with survivorship (delisted names) included. Report luck vs skill: a good outcome from a bad decision is common.
- **Sample size.** PSE has a few hundred listings, many thin. 1y and 10y windows overlap, so independent samples are few. 10y labels from 2000-2016 starts means ~16 starts, effectively a handful of regimes. Expect wide error bars. Say so in the paper.
- **Leakage.** Use walk-forward with purge and embargo, never random CV. News must carry true publish time. No LLM whose training data postdates the decision date.
- **News history.** GDELT tone is the PH study's source; its coverage in the 2000s is thin and event-coded (verify date coverage from the docs before relying on it, this is from memory). PH archives (Inquirer, Philstar, BusinessWorld, Manila Bulletin) need scraping and licensing check.
- **Edge may be zero.** The MDPI result says sentiment alone gave no reliable edge. A null result is still publishable if the grading framework is the contribution.

## 6. Model design (non-LLM)
- Stage A, features: price, volume, valuation, macro (BSP rates, PH CPI, PHP/USD, oil), global (S&P, VIX), plus news features.
- News features option 1: bag-of-words / FinBERT-like classical sentiment (cheap, weak).
- News features option 2: TypeSafe Jev. It returns typed probabilities per question (Noul = yes/no probability, Score = graded intensity). Per its [feature-discovery cookbook](https://docs.typesafe.ai/cookbooks/autoresearch_feature_discovery.md): an LLM proposes questions, Jev answers per document, CatBoost trains on the answer columns, a feature is kept only if check-set error drops. Cookbook demo: RMSE 0.703 raw text to 0.456 with 20 features, one dataset, TypeSafe-reported. Jev is hosted, waitlisted, closed weights, vendor benchmarks not independently reproduced. Lookahead risk: Jev's own training data cutoff is unknown. Test on post-cutoff periods or mask entity names/dates.
- Stage B, decision: boosted tree (LightGBM/CatBoost). Outputs: P(outperform at 1y), P(outperform at 10y), then position size from a rule (fractional Kelly or volatility target) on top of the probability. Keep sizing as code, not learned.
- Stage C, grader: for each human decision (asset, date, size), compute information-set-at-date features, the model's decision, and realized excess return. Metrics: agreement rate, return gap if human followed model, return gap by bias archetype.

## 7. Paper skeleton
1. Problem: can a transparent model, using only what was knowable then, tell good decisions from bad ones.
2. Data: PH point-in-time corpus, price/macro, labeled decisions.
3. Model and grader.
4. Results: model vs archetypes, vs real proxy data, regime split.
5. Limits: small N, regime dependence, no causal claim.
6. PH contribution: first open PH dataset of this kind (if we release it).

## 8. Next steps (proposal, not started)
- [ ] Joseph and Daniel pick the human-decision source (synthetic first, real proxy second, PH survey third).
- [ ] Check PSE data licensing and what PSE EDGE exports.
- [ ] Verify GDELT PH coverage by year, and test one PH archive scrape.
- [ ] Request Jev access if we want the news-feature route, or default to classical features.
- [ ] Prototype on PSEi only with archetype investors, walk-forward, one weekend.
- [ ] Read in full before citing: Mimicking Finance, Zhang 2505.16136, MDPI JRFM 18(8):412.

## 9. Answers received (2026-11-30)
- Goal: personal use plus papers. Not a product.
- Synthetic-investor study acceptable for paper one.
- Reviewers: professors who work at the BSP can check labels, costs, regimes.
- New ask: use stock simulation sites (virtual money, leaderboards) as a data source, and fast-forward them to run many runs.

## 10. Simulator route
### What exists (PH first)
| Site | What it is | Notes |
|---|---|---|
| [Investagrams Trading Cup](https://www.investagrams.com/daily/?p=7285) | PH contest, PHP 100,000 virtual money, PSE plus crypto plus US, fees auto-calculated, web and app, cash prizes. Runs yearly (2019, 2022 SEC Investa Cup, 2024). | Best PH candidate. Real PSE prices, so behavior is tied to real news days. |
| PSE Academy student game | [Planned gamified game: virtual money, leaderboards, rewards](https://asianjournal.com/business/play-to-invest-philippine-stock-exchange-to-launch-gamified-stock-trading-for-filipino-students/); pilot for overseas schools in 2026 | Official PSE channel. Best route via your BSP professors. |
| Older PSE contests | [2003 online tournament](https://varsitarian.net/pharmacy_student_tops_online_stock_tournament/) used real PSE rules, commission, fees, tax; Stock X Challenge (P10M virtual) | Rules are a free source for the fee model. Trade logs unlikely to still exist. |
| GCash investing game | [Trial feature, window ended](https://www.rappler.com/business/gcash-launches-gstocks-game-prepare-users-trading-platform/) | Not usable. |
| Global | MarketWatch Virtual Stock Exchange, Wall Street Survivor, broker paper accounts (Webway, TradeStation, Thinkorswim), per [roundups](https://www.nerdwallet.com/investing/learn/virtual-trading-stock-market-simulators) | Mostly US. Leaderboards, not research data. |

### Academic precedent (good for novelty framing and for reviewers)
Simulation-game data is an accepted source in behavioral finance: [JSE Investment Challenge](https://www.emerald.com/rbf/article-pdf/16/1/167/9528313/rbf-01-2022-0027.pdf), [Saxo two-index game](https://core.ac.uk/download/141438943.pdf), da Costa et al. 2023 PLOS ONE (reference-point study, data reportedly on GitHub, no link found), [limit-order study (UCLouvain)](https://research.dial.uclouvain.be/bitstreams/274b84da-36e1-4906-985c-d005f5cac37c/download). Common caveat in all: external validity (fake money, contest incentives).
Consequence: the novelty claim moves to the Philippines, point-in-time news, and model-based grading, not "simulator data".

### Can we source data from them?
- Public leaderboards: ranks and total returns only. Not decisions. Not enough to train a decision grader.
- Per-trade logs: private to each account. Only available through a data-sharing agreement with the organizer (Investagrams, PSE Academy) with participant consent and ethics review. This is the real path. Use the BSP professors as the door-opener.
- Scraping leaderboards: check each site's terms and robots first. Low value anyway.
- Behavior caveat: leaderboard contests reward lottery-style risk taking, so label it "contest behavior", a separate population from real retail.

### Reverse-engineering and fast-forwarding: recommendation
- Do not reverse-engineer third-party sites. Not needed, ToS and legal risk, and they run on live prices, so they cannot be time-lapsed anyway.
- Build our own replay engine instead. Same idea, legal, and faster: step through historical PSE data day by day with only the information available then, apply PSE commission, fees and tax (copy from the published contest rules), and run archetype investors through it thousands of times.
- Engine choice: event-driven for realism ([NautilusTrader, Zipline, Backtrader compared](https://dev.to/pickuma/python-backtesting-frameworks-compared-backtrader-vectorbt-and-zipline-reloaded-41l8)), vectorized ([vectorbt](https://dev.to/pickuma/quantconnect-vs-backtrader-vs-vectorbt-which-to-start-with-in-2026-4954)) for bulk runs. Daily bars, long-only, one stock list: a small custom loop in Python may beat any framework. Benchmarks in those sources are blog level, recheck before choosing.
- What "boosting the model" with many runs can and cannot do:
  - Can: generate many labeled (state, decision, outcome) rows from archetypes with varied parameters, plus block-bootstrapped and regime-resampled market paths for robustness tests.
  - Cannot: create new real news or new regimes. Resampled paths drop the news link.
  - Circularity risk: a model trained on archetype decisions learns the generator. Fix: hold out whole archetypes and whole years, and validate against any real contest data we get.
  - Fast-forward is for archetype agents only. Real human behavior cannot be sped up.

### Updated plan
1. Build the replay engine on PSEi and top-N PSE stocks with real fees. Done when one archetype runs 2000-2025 in seconds.
2. Calibrate archetype parameters from the bias literature plus public contest result pages.
3. Run archetypes x parameters x start dates. Label decisions at 1y and 10y.
4. Train the boosted tree on information-at-date features. Walk-forward only.
5. In parallel, send a data-sharing request (aggregate or anonymized per-trade logs) to Investagrams and PSE Academy via the BSP professors, with a consent and ethics plan.
6. Paper 1: synthetic-archetype grading study. Paper 2 if data arrives: real contest participants vs archetypes vs model.

## 11. Open questions
- Which professor and which BSP unit? Ask them first about PSE Academy and ethics-board needs.
- Fee and tax schedule: confirm current PSE rates with the professors, do not hardcode from old contest rules.
- Stock universe: PSEi 30 only, or all listed incl. delisted for survivorship? Recommendation: include delisted.
- Paper 1 target journal or conference (BSP review, Philippine Review of Economics, a behavioral finance venue)?
