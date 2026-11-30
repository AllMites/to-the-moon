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
