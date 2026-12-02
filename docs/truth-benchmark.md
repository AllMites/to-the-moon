# Benchmark series (lane T2)

`uv run python -m ttm.truth.benchmark [--tracking]` writes `<data root>/truth/benchmark.parquet`: `day, ret, level, source`. Code: `src/ttm/truth/benchmark.py`. Raw EDGE responses are cached in `<data root>/raw/t2/` (one request per second).

## FMETF on PSE EDGE

- EDGE lists it as **AETF**, "ATR FAMI Philippine Equity Exchange Traded Fund, Inc., formerly First Metro Philippine Equity Exchange Traded Fund, Inc." Company id 649, security id 592. Found by: the company directory search with sector `ETF` returns exactly this one row (a search for the ticker "FMETF" or "First Metro" returns nothing; the company page text states the rename). Listed 2013-12-02.
- Daily bars from the same chart endpoint `fetch.py` uses (`/common/DisclosureCht.ax`): 3,164 bars, **first 2013-12-02, last 2026-12-01** (as of the run). Close range 71.2 to 136.7; largest daily moves -16.3% (2020-03-19) and +6.3% (2026-06-15).
- Distributions: **none recorded.** EDGE's Dividends and Rights tab for company 649 returns "no data" for both dividends and rights. So the series is the fund's traded price return, and no distribution is missing from it as far as EDGE shows. Not verified: whether the fund's price embeds reinvested income (it is an index fund with no payouts), and the AETF store bars come from the same feed. Lane T1's actions need not be merged for this series.
- Verified by a real request on 2026-12-03: the directory search, the chart response (all of the above), and the dividends and rights pages. Cached under `raw/t2/`.

## Proxy (before FMETF and on any gap)

At each month end, the 30 names with the highest trailing 126-bar median traded value (bars up to that day; decision-21 segments via `seg_symbol`), weighted by that median with a 15% cap per name (excess pushed to the others pro rata), held buy-and-hold to the next month end. AETF is excluded from its own proxy. A name must have traded in the last 5 market days. Close-to-close returns, forward-filled over missing bars; no dividends or splits beyond decision 21 (price return).

## Chain

Proxy until FMETF has two consecutive market-day bars, FMETF after: `ret` is FMETF's close-to-close return on days with a bar on that day and the previous market day, otherwise the proxy return (so the first FMETF day, 2013-12-02, and the two days 2023-04-13 and 2023-04-14 after an FMETF gap use the proxy). First row is the base: ret 0, level 1.0 on 2010-07-01. 3,935 rows to 2026-12-01: 3,162 `fmetf`, 773 `proxy` (770 before 2013-12-02, 1 on 2013-12-02, 2 gap days). Final level 1.745.

The calendar is the days the store has bars for. The store is sparse before 2011 (61 days in 2009, 146 in 2010, normal from 2011; gaps of 34 days in Dec 2009, 25 in Mar 2010, 59 in Aug-Sep 2010), so proxy "daily" returns in 2010 span several market days; the 2010-09-20 row (+20.3%) is a 59-day return. A full 126-bar window exists only from mid-2010, which is why the series starts then.

## Proxy versus FMETF, overlap 2013-12-03 to 2022-12-29 (2,208 days; data after 2022 is not used here)

| Measure | Value |
|---|---|
| Annualised tracking error (daily differences) | 9.1% |
| Correlation of daily returns | 0.88 (0.93 on weekly returns; weekly TE 6.8%) |
| Compounded return over the overlap | proxy -1.6%, FMETF +1.0% |

Return difference per calendar year (proxy minus FMETF):

| Year | Proxy | FMETF | Diff |
|---|---|---|---|
| 2013 (Dec only) | -5.5% | -4.5% | -1.0% |
| 2014 | +24.2% | +22.5% | +1.7% |
| 2015 | -8.9% | -3.0% | -5.9% |
| 2016 | -3.6% | -0.4% | -3.2% |
| 2017 | +26.4% | +15.5% | +10.9% |
| 2018 | -10.4% | -14.6% | +4.2% |
| 2019 | +2.9% | +5.3% | -2.4% |
| 2020 | -3.9% | -8.0% | +4.1% |
| 2021 | -1.9% | +0.3% | -2.2% |
| 2022 | -13.0% | -6.7% | -6.3% |

**How good is the proxy:** moderate to poor as a level, usable as a direction. It follows the market (daily correlation 0.88, weekly 0.93, same sign in most years) but tracks the fund with a 9% annual error, and single years differ by up to 11 points (2017) in either direction. Over nine years it ends 2.6 points apart in total, so there is no steady bias, only noise. Causes seen: the proxy is an equal-ish, liquidity-weighted basket of 30 names, not the PSEi's free-float weights; EDGE prices are unadjusted, so splits, rights and dividends hit the proxy names while FMETF owns the same events inside its NAV; FMETF is quoted as a thinly traded ETF price that may lag or overshoot the index (suspected, not checked: the worst single-day gap, 2017-06-05, is FMETF -7.5% against proxy +1.2%). Use FMETF where it exists; treat 2010-2013 benchmark-relative results as indicative, with a tolerance of roughly 10 points a year. Tracking numbers are for the 2013 to 2022 overlap only, and the pre-2011 sparse store adds more noise than the overlap shows.
