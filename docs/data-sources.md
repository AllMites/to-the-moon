# Data sources (lane D)

Probed 2026-11-30 from this machine with plain HTTP clients. "Verified" means a request
returned real rows; nothing here is from memory alone. Code: `src/ttm/data/fetch.py`.

## What works

| Series | Source | Verified coverage | Delisted names | Terms |
|---|---|---|---|---|
| PSE stocks, daily OHLC + traded value | PSE EDGE chart endpoint (`/common/DisclosureCht.ax`, per company + security id) | 2009-08-03 to today for every name tried (SM, AC, ALI, BDO, JFC, TEL). Older listings (AC, listed 1976) also start 2009-08-03: that is EDGE's floor. | **No.** Search and directory return active companies only (MPI, EDC, SMDC all return nothing). | EDGE footer: materials for "personal, non-commercial use". Research use is arguably inside that; do not redistribute raw data. Confirm with PSE (HUMAN.md). |
| PSE listings + listing date | PSE EDGE company directory (`/companyDirectory/search.ax`) | 284 active companies, listing dates back to 1927 | No | same |
| BSP policy rate | BIS SDMX `WS_CBPOL/D.PH` | daily, 1990-03-26 onward | n/a | BIS: free reuse with attribution |
| PH CPI | BIS SDMX `WS_LONG_CPI/M.PH.628` | monthly, 1957 onward (latest vintage only) | n/a | BIS |
| PHP per USD | BIS SDMX `WS_XRU/D.PH.PHP.A` | daily average, 1978 onward | n/a | BIS |
| VIX | FRED `VIXCLS` | daily, 1990 onward | n/a | FRED public CSV, cite CBOE |
| Brent oil | FRED `DCOILBRENTEU` | daily, 1987 onward | n/a | FRED, cite EIA |
| S&P 500 | Yahoo chart API `^GSPC` | daily, 1970 onward | n/a | Yahoo terms: personal use; FRED `SP500` is only 10 years |

## What does not work (checked)

- **yfinance / Yahoo `.PS` tickers:** `SM.PS`, `ALI.PS`, `BDO.PS`, `JFC.PS`, `TEL.PS` and others return 404. `PSEI.PS` returns one bar (the latest day). Yahoo no longer serves PSE history. Not usable.
- **Stooq:** now serves a JavaScript bot check instead of CSV. Not usable without a browser; not attempted further.
- **FRED PH monthly series:** the IDs tried (`PHLCPIALLMINMEI`, `CCUSMA02PHM618N`, `INTDSRPHM193N`) return 404; FRED's PH coverage is mostly annual World Bank series. BIS replaces it.
- **PSEi index history:** no free, verified source found. EDGE shows only today's index value. Yahoo has one bar.

## Missing, and what it costs

1. **PSE prices before 2009-08-03.** The plan says 2000-2025; free data supports 2009-08 to now (about 17 years). 10-year labels then have start dates 2009-2016 only (8 starts). Options: buy history (PSE data products, Bloomberg/Refinitiv via a university), or narrow the paper to 2009 onward.
2. **PSEi history.** Benchmark for excess returns. Stopgap: an equal- or value-weighted index built from the stored names (value weights need shares outstanding, not fetched). The official PSEi series needs a paid or institutional source.
3. **Delisted names (survivorship).** EDGE drops them entirely, with their prices. No free source with prices for delisted PSE stocks was found. The store supports them (`listings.delisted_on`, bars stop at delisting, `universe(day)` is point-in-time), and `fetch.py --delistings FILE` imports hand-checked delisted names with cited dates from PSE delisting notices, but **with no prices** they cannot be traded in the replay.
4. **Corporate actions.** EDGE prices are treated as unadjusted; splits and dividends are not fetched. Total-return labels will understate dividend-paying names until EDGE's "Dividends and Rights" page is scraped.
5. **Volume.** EDGE gives traded value (PHP), not shares. Stored `volume` = value / close (approximate); raw `value` is kept.
6. **Macro vintages.** BIS gives the latest revised CPI, not first-release values. The store supports vintages (`as_of` per row) but only fixtures use them. Small leakage risk from CPI revisions and rebasing; document in the paper.

## Bounding the survivorship bias (do not fabricate the missing data)

With only active names, any PSE universe drawn from EDGE is survivors-only and overstates returns. Paper rule:
- Label every real-data result "survivors only, 2009-08 onward".
- Count delisted names per year from PSE delisting notices (HUMAN task; the count is not known yet) and import them with `--delistings` so `universe()` shows how much of each year's universe is missing.
- Report a sensitivity band, not a point fix: rerun labels assuming each missing name's return from its last universe day to delisting was -100% (failure), 0% (flat) and the median tender premium for buyouts. The spread across scenarios is the bias bound. `tests/data/test_data_store.py::test_survivorship_bias_visible` shows the direction on fixture data.
- Delisting reason matters: PSE delistings include voluntary tender offers (often at a premium) as well as failures, so the bias sign per name is not fixed.

## Corporate-action breaks and bad prices (decision 21)

Applied in the store on read (`load_bars`, `universe`, `segments`), so every consumer sees it. Report: `uv run python -m ttm.data.quality` writes `docs/data-quality.md`.
- Bars with any OHLC <= 0 (or null) are dropped and logged, never filled.
- A close-to-close move with |close / prev - 1| > `BREAK_THRESHOLD` (0.6, PSE limit +-50% plus margin; `threshold=` on each call) cuts the series. The earlier segment keeps the symbol and is delisted on the break day (`segments()` reason `corporate_action_break`; bars stop before it, as for any delisting, so it exits at its last close). The later segment is `SYM#2`, `SYM#3`, ..., listed from the break day. Prices are never adjusted.
- Exception: a jump the next known bar reverses to within the threshold is a bad print (spike), kept and reported, not cut.
- Point-in-time: segments are computed from bars with as_of <= the query as_of over the whole history, never later ones. A jump is only cut once the next bar is known and does not reverse it; until then it is pending and stays in the current segment (so a query as_of the jump day still sees one unadjusted jump return for that day).

## Point-in-time rules (as_of)

| Series | as_of |
|---|---|
| PSE bar for day d | d (known after the close; the engine decides whether trades fill at d close or d+1 open) |
| BSP policy rate effective d | d |
| PH CPI for month m | last day of m + 10 days (PSA releases in the first week; conservative) |
| PHP/USD daily average for d | d + 1 |
| S&P 500, VIX, Brent for d | d + 1 (US close is after the Manila close) |

## Fixtures

`ttm.data.fixtures.build(root)` writes a fabricated dataset (source = "fixture"): six symbols 2010-2020 including one failure (DDD, delisted 2015-03-31), one buyout (EEE, 2018-09-28), one IPO (CCC, 2012-06-01), one corrected bar and one revised CPI vintage. Tests and downstream lanes use it with no network. Never mix fixture and real data in one root.

## Running a real fetch

```
uv run python -m ttm.data.fetch                 # all ~284 active names + macro into data/
uv run python -m ttm.data.fetch --symbols SM,AC --skip-macro
uv run python -m ttm.data.fetch --skip-pse      # macro only
```
Polite: one EDGE request per second. A full run is roughly 300 requests.
