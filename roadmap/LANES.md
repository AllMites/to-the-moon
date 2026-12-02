# Lanes: Paper 1 (synthetic-archetype grading study, PSE)

Tier: **medium**. Planner: session model. Spec: [docs/idea-01-feasibility.md](../docs/idea-01-feasibility.md) sections 6, 7, 10.
Target branch: `main`. Gate: `gates/run.sh` (ruff + pytest). Fast: `gates/run.sh --fast <files>`.
Package: `src/ttm/`. Shared contracts live in `src/ttm/contracts.py` (wave 0, frozen; lanes import, never edit).

Paper 1 done = reproducible `gates/paper.sh` builds `paper/paper.md` with real numbers from `python -m ttm.runs`, every figure and table scripted, limits section honest about small N.

## Waves

| Lane | Subject | Files it may edit | Wave | Model / effort | Depends on | Done when |
|---|---|---|---|---|---|---|
| W0 | Scaffold, contracts, gate, decisions doc | repo root, `src/ttm/contracts.py`, `pyproject.toml`, `docs/decisions.md` | 0 | planner, inline | - | `gates/run.sh` green on empty tests |
| D | PSE price + macro point-in-time store, delisted names | `src/ttm/data/**`, `tests/data/**` | 1 | Opus 5.5 medium (core: leakage) | W0 | loader returns bars with `as_of` stamp; delisted included; survivorship test |
| E | Replay engine, fee and tax model | `src/ttm/engine/**`, `config/fees.toml`, `tests/engine/**` | 1 | Opus 5.5 medium (core: money math) | W0 | one buy-and-hold run 2000-2025 in seconds; fees match config; no future bar visible |
| N | News corpus: GDELT PH coverage by year, loader, publish-time check | `src/ttm/news/**`, `docs/news-coverage.md`, `tests/news/**` | 1 | Sonnet (research) | W0 | coverage table per year; loader with true publish time |
| A | Archetypes: momentum chaser, disposition seller, DCA, buy-and-hold, news-reactor, param grids | `src/ttm/archetypes/**`, `docs/archetypes.md`, `tests/archetypes/**` | 1 | Sonnet, tight brief | W0 | each policy implements `Policy`; params cite the bias literature in docs |
| P | Paper skeleton + bib + build | `paper/**` | 1 | Sonnet | W0 | `gates/paper.sh` builds skeleton with placeholders |
| L | Labels (excess return 1y/10y, risk adjusted, after fees) + run orchestrator | `src/ttm/labels/**`, `src/ttm/runs/**`, `tests/labels/**`, `tests/runs/**` | 2 | Opus 5.5 medium (leakage) | D, E, A | `python -m ttm.runs` emits labeled decision table; thousands of runs |
| F | Features: market, macro, classical news (Jev adapter optional, off by default) | `src/ttm/features/**`, `tests/features/**` | 2 | Sonnet | D, N | feature table as-of date, no future values (test) |
| M | Walk-forward LightGBM, purge and embargo, sizing rule as code | `src/ttm/model/**`, `tests/model/**` | 3 | Opus 5.5 medium | L, F | walk-forward predictions; leak test fails if split is random |
| G | Grader: agreement, return gap if model followed, gap by archetype | `src/ttm/grader/**`, `tests/grader/**` | 3 | Opus 5.5 medium | L, M | grader table per archetype and regime |
| R | Evaluation: held-out archetypes and years, block bootstrap, regime split, figures | `src/ttm/eval/**`, `paper/figures/**` | 4 | Sonnet | G | all paper figures and tables scripted |
| P2 | Fill paper with real numbers, limits, reproducibility appendix | `paper/**` | 5 | Sonnet | R | `gates/paper.sh` full draft, no placeholders |

Review (medium): one Opus medium reviewer per wave, all lanes in that wave, fixes in each lane's file set as a separate commit, reports the rest. No visual audit (no UI). Reviews after waves 1, 2, 3; wave 4 and 5 gate only.
Human lane: [HUMAN.md](HUMAN.md). Nothing in the build waits on it; fee numbers and data licences land as config changes when answers arrive.

## Status
- [x] W0  - [x] D  - [x] E  - [x] N  - [x] A  - [x] P (merged, skeleton only)
- [x] L  - [x] F
- [x] M  - [x] G  (wave 2 reviewed and merged, H1, H2 merged)
- [x] R (merged, awaiting final real run)
- [x] P2 (draft complete; human markers in paper/TODO.md)

---

# Lanes: Track 2 (strategy research factory)

Tier: **medium**. Spec: [docs/prd-research-factory.md](../docs/prd-research-factory.md). Target branch: `main`. Gate: `gates/run.sh`.
Contracts (wave 0, frozen): `src/ttm/research/contracts.py`. Panel loader and sealed-data lock: `src/ttm/research/panel.py` (planner only).
Real data: lanes set `TTM_DATA_DIR=F:/Documents/Repositories/to-the-moon/data` and write only their own files under `data/truth/`, `data/trials/` or `data/raw/<lane>/`.

| Lane | Subject | Files it may edit | Wave | Model / effort | Depends on | Done when |
|---|---|---|---|---|---|---|
| X0 | Contracts, panel, control schema | `src/ttm/research/contracts.py`, `panel.py`, `control/**` | 0 | planner, inline | - | panel builds on real data; vault test |
| T1 | Dividends and corporate actions, total-return series | `src/ttm/truth/actions.py`, `adjust.py`, `tests/truth/test_actions.py`, `docs/truth-actions.md` | 1 | Opus 5.5 medium | X0 | `actions.parquet` real; every >60% break explained or flagged |
| T2 | Benchmark: FMETF plus pre-2013 proxy | `src/ttm/truth/benchmark.py`, `tests/truth/test_benchmark.py`, `docs/truth-benchmark.md` | 1 | Sonnet | X0 | `benchmark.parquet` real; tracking error of proxy vs FMETF stated |
| T3 | Spread estimate, board lots, cost model | `src/ttm/truth/liquidity.py`, `costs.py`, `config/pse_lots.toml`, `tests/truth/test_liquidity.py`, `docs/truth-costs.md` | 1 | Sonnet | X0 | `liquidity.parquet` real; cost function tested |
| C | Court: builder, simulator, statistics, registry | `src/ttm/research/build.py`, `sim.py`, `stats.py`, `court.py`, `registry.py`, `tests/research/test_court*.py`, `docs/court.md` | 1 | Opus 5.5 medium | X0 | noise passes <= 5%; planted edge found; look-ahead caught |
| PT1 | Portal shell on fixture data | `portal/**`, `tests/portal/**` | 1 | Opus 5.5 medium (art) | X0 | `python -m portal.build` writes six-screen `portal/index.html` |
| S1 | Price and volume signal families | `src/ttm/research/signals/price.py`, tests | 2 | Sonnet | C | each family passes the truncation test |
| S2 | Calendar and dividend families | `signals/calendar.py`, `signals/dividend.py`, tests | 2 | Sonnet | C, T1 | same |
| S3 | Macro and news families | `signals/macro.py`, `signals/news.py`, tests | 2 | Sonnet | C | same |
| Q | Idea queue and control reader | `src/ttm/research/control.py`, `ideas.py`, tests | 2 | Sonnet | X0 | reads and validates `control/` |
| SR | Search runner and first sweep | `src/ttm/research/search.py`, `__main__.py`, tests | 3 | Opus 5.5 medium | S1-S3 | sweep logged in `data/trials/` |
| K | Book: combiner, sizing, order list | `src/ttm/research/book.py`, tests | 3 | Opus 5.5 medium | C | board-lot order list for a capital figure |
| L | Ledger, hash chain, GitHub Actions job | `src/ttm/research/ledger.py`, `ledger/**`, `.github/workflows/ledger.yml`, tests | 3 | Sonnet | K | one entry written and verified |
| PT2 | Portal on real outputs | `portal/**` | 3 | Opus 5.5 medium (art) | PT1, C | six screens from real files |
| V | Verdict report | `docs/factory-verdict-1.md`, `src/ttm/research/report.py` | 4 | Sonnet | SR | table per family, honest |
| I | Idea rounds (agents propose, court scores) | `control/ideas/**`, `signals/ideas_*.py` | 4 | Opus 5.5 medium | SR | 2 rounds logged |

Review (medium): one Opus medium reviewer per wave. Wave 1 review must cover leaks in T1 and C. Portal gets a visual check in wave 3 only.
Human lane: passbox. Nothing here waits on it.

## Status (track 2)
- [x] X0
- [x] T1  - [x] T2  - [x] T3  - [x] C (reviewed)  - [x] PT1
- [x] S1 (incl. calendar)  - [ ] S2 dividend families: blocked, no dividend history before late 2025 (decision 37)  - [x] S3  - [x] Q
- [x] SR (searches 1 and 2 run: 0 of 205 survive)  - [x] K  - [x] L  - [x] PT2 (issue buttons)
- [x] V (`docs/factory-verdict-1.md`)  - [ ] I idea rounds: 3 ideas queued in `control/ideas/`, next is the hold-until-it-drops-out rule (needs a builder change)
