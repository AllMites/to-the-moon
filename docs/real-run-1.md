# Real run 1: first sanity run on PSE data

**This is a first sanity run, not a result.** It checks that the pipeline runs end to end on
real data and shows where the pipeline and the data break. No number here belongs in the
paper. The benchmark is distorted by unadjusted price jumps, the model almost never acts, and
the grid is a small slice.

## Inputs
- Store: `data/` copied from the main checkout: bars 780,071 rows, 281 symbols, 2009-08-03 to
  2026-11-27; listings 284; macro 6 series (BIS, FRED, Yahoo). No PSEi, so the benchmark is
  equal weight (EW). No delisted names in the store. No `data/news.parquet`, so there is no news
  archetype and the news features are null.
- 35 bars (24 symbols) have open = close = 0. They are now dropped and reported, never filled.
  There are 24 `invalid_price_dropped` warnings and 30 `stopped_trading_no_delisting` warnings
  in `data/runs.warnings.parquet`.

## Commands and wall times (32-core Windows box)
| Step | Command | Wall |
|---|---|---|
| runs | `python -m ttm.runs --real --archetypes momentum,disposition,dca,buyhold --every-months 12 --params-per-archetype 3 --workers 16` | 206 s |
| model | `python -m ttm.model --real --predict-every 1 --train-every 5` | 83 s |
| grader | `python -m ttm.grader --runs data/runs_predyears.parquet --preds data/predictions.parquet --macro data/macro.parquet` | 3 s |

`runs_predyears.parquet` is the runs table with `day >= 2011-01-03` (the first predicted day).
2009-2010 have no walk-forward fold.

## Runs
204 runs (4 archetypes x 3 param sets x 17 yearly starts). 29,922,678 recorded decisions,
259,218 executed (**executed share 0.87%**).

| archetype | rows | executed | executed share |
|---|---|---|---|
| momentum | 185,664 | 120,661 | 65.0% |
| disposition | 20,940,429 | 137,811 | 0.66% |
| buyhold | 6,234,698 | 746 | 0.01% |
| dca | 2,561,887 | 0 | 0% |

The huge row counts are daily drift top-ups below `min_order_value` (5,000 PHP). DCA spreads
2-10% of cash over about 240 names, so every order is about 80-420 PHP and none executes.

Null labels among executed decisions: **1y 8.2%** (2026 decisions and other windows that run
past the end of the data), **10y 69.9%** (as expected, decisions after about 2016).

## Model
16 folds (2011-2026), 7 of them with a 10y model (2020-2026). 915,545 prediction rows.
The mean p_out_1y is 0.12, and the model chooses hold on 99.98% of rows (110 buys, 110 sells).
Kelly at fraction 0.25 with payoff 1 needs p > 0.6 to clear the 0.05 action threshold.

## Grader (1y)
Join loss **0.0%**. It was 8.8% before the no-bar-day fix (see below).

| archetype | n graded | agreement | mean archetype ret | mean model ret | mean gap |
|---|---|---|---|---|---|
| ALL | 231,517 | 0.012% | -0.0018 | -0.0000 | +0.0018 |
| momentum | 107,442 | 0.007% | -0.0035 | -0.0000 | +0.0034 |
| disposition | 123,678 | 0.017% | -0.0003 | -0.0000 | +0.0003 |
| buyhold | 397 | 0% | -0.0198 | 0.0000 | +0.0198 |

Luck vs skill, 1y: among good outcomes, the share the model agreed with is 0.76 (ALL). This
is mostly an artifact. With p_out about 0.12, every sell scores about 0.88, so good sells
count as "skill". The 10y horizon has 71,583 graded rows, but all of them have a null
p_out_10y: 10y-labeled decisions are from 2011-2015, and 10y folds start in 2020.

## Why these numbers are not meaningful yet
1. **EW benchmark polluted by unadjusted prices.** There are 17 daily moves above +100%
   (for example PA +17,000% on 2019-12-04, and DITO, OM, COSCO, WEB, MARC, GREEN about
   +100x). These look like reverse splits or ticker reuse. The daily-rebalanced EW index has
   +47% to +98% days, and it grew 4.7x in 2010. So the base rate of "outperform" is about 12%.
2. **The model barely acts**, so agreement is close to zero by construction and the return gap
   is roughly minus the archetype's own return.
3. **Scale mismatch in the return gap.** The model's weight is per name and capped at 0.25,
   and is about 0 here. Archetype weights are portfolio weights. A 10y gap would also reuse
   the model weight that was sized on 1y.
4. A small grid with yearly starts, no news archetype, no delisted names.

## Fixes made in this run (see git log)
- Zero-price bars are dropped in labels, features, runs and the model. Before the fix, they
  made the EW benchmark infinite on 11 days in 2020-2021. That silently nulled every 1y
  label over those days and every 10y label from 2011.
- Model prediction rows now cover no-bar days inside a symbol's listed span. Join loss went
  from 8.8% to 0%.
- Runs label executed decisions only. `--params-per-archetype K` was added for small grids.
