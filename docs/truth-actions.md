# Corporate actions and total returns (lane T1)

Code: `src/ttm/truth/actions.py` (fetch, CLI `uv run python -m ttm.truth.actions`),
`src/ttm/truth/adjust.py` (`returns()`), tests `tests/truth/test_actions.py`.
Output: `<data root>/truth/actions.parquet` (schema in `ttm.research.contracts.ACTIONS`).
Raw EDGE responses: `<data root>/raw/t1/` (a rerun reads them; `--refresh` refetches).
Numbers below are from the real run of 2026-12-03 on the main store (284 companies, 0
failed, 356 EDGE requests at 1 per second).

## Headline

**PSE EDGE only keeps recent corporate actions.** Dividends: about the last 12 months.
Disclosures (par value changes, name changes, dividend declarations): from about
2024-12 on. So `actions.parquet` covers late 2024 to now, and **1 of the 48 decision-21
breaks (2009-2026) is explained**; the other 47 stay cut exactly as the store cuts them.
Dividends before about 2025-12 are missing, so `ret` is still a price return for most of
history. Total-return research before 2025 needs another source (see the last section).

## What EDGE provides (verified by real requests)

| Endpoint | What | Depth found |
|---|---|---|
| `POST /companyDirectory/search.ax` | listed companies, cmpy_id, symbol | active only (284) |
| `POST /companyPage/dividends_and_rights_list.ax?DividendsOrRights=Dividends` (`cmpy_id`) | per company: security, type (Cash / Stock / Property), rate, ex, record, payment date, circular, disclosure id | about 12 months by ex-date (AC: 15 rows back to 2025-12-02); no paging; `fromDate`, `pageNum`, `year` are ignored |
| `POST /disclosureData/dividends_and_rights_info_list.ax` | the same for all companies | 551 rows; same window plus a few stale TBA rows back to 2015 |
| `POST /announcements/search.ax` (`tmplNm`, `companyId`, `fromDate`, `toDate`) | disclosure index: company, template, date and time, circular, id | from about 2024-12-03; any window before returns `[Total 0]` (tried 2013, 2015-16, 2020, 2023, 2024-H1) |
| `POST /listingNotices/search.ax` | listing notices (stock dividend additional listings, rights, IPOs) | same window; no split notices found |
| `GET /openDiscViewer.do?edge_no=`, `GET /downloadHtml.do?file_id=` | one disclosure: date, main document HTML | any id you already have |

Templates used: "Declaration of Cash Dividends" and "Declaration of Stock Dividends"
(index search `Dividend`, 1,025 rows), "Change in Par Value" (14 rows; PSE form 4-12,
which is how PSE companies split and reverse split), "Change in Corporate Name and/or
Stock Symbol" (29 rows). Searches for `Split` and `Reverse` match no template.

## How rows are built

- **cash_div / stock_div**: from each company's dividends table, common shares only
  (security `COMMON`; preferred issues are skipped, 248 rows). `as_of` = date of the
  disclosure the row links to (from the index search, else the viewer page). That
  disclosure is sometimes an amendment filed after the ex-date (8 rows: AREIT, ASLAG x2,
  BKR, MACAY, SBS, SEVN, VREIT); there `as_of` = ex-date, since a dividend cannot go ex
  before it is declared (source tagged `:as_of=ex_date`). Otherwise as_of is the linked,
  possibly amended, disclosure: it can be later than the first announcement, never
  earlier. A bare number rate is read as PHP per share. `ratio` is null for cash_div,
  `cash` is null for the other kinds.
- **split**: from "Change in Par Value". Disclosures with the same old and new par are
  one action; the latest decides, `as_of` is the earliest. It counts as a split only if
  the share count ratio (issued shares after / before) matches old par / new par within
  1%. Par cuts with no share change (ECVC 1.00 to 0.80, MGENR) are capital restructurings,
  not splits; FOOD (par 0.50 to 0.10 while shares go 2.5bn to 8.5bn) is inconsistent and
  skipped. **EDGE never states the effective trading date**, so `ex_date` is null and
  `adjust` places it (below).
- **rename**: ratio 1, `ex_date = as_of` = disclosure date (EDGE gives no effective date).
  Amendments filed in different years appear as separate rows. Renames do not change
  returns: EDGE files a company's whole history under its current symbol.
- Skipped and counted in the run summary (never silent): property dividends 6 (shares of
  another company: ABA, BKR, DFNN, GREEN, JOH, MACAY), ex-date TBA 15, non-PHP cash 18
  (MFC and SLF in CAD, OGP in USD, CNPF and PIZZA written only in words), par-only 2,
  inconsistent par 1.

## Actions per kind per year

By ex-date (undated splits by as_of). 279 rows.

| year | split | stock_div | cash_div | rename |
|---|---|---|---|---|
| 2018 | 0 | 0 | 1 | 0 |
| 2024 | 0 | 0 | 0 | 2 |
| 2025 | 2 | 1 | 32 | 5 |
| 2026 | 2 | 2 | 227 | 5 |

The 2018 row is a stale PHA entry EDGE still lists. Splits: TUBIG 10:1 (as_of 2025-03-11),
LPC 1:100 (2025-08-29), ECVC 8:1 (2026-03-26), SPM 1:1000 (2026-11-12). Stock dividends:
MACAY 21% (ex 2025-11-26), MFIN 0.56% (2026-08-27), COL 60% (2026-10-19).

## Total-return rules (`adjust.returns`)

- On the first bar on or after an action's ex-date, if `as_of <= that day`:
  `ret = m * (close + cash) / prev_close - 1`, `oret` the same with opens; m = split
  ratio or 1 + stock dividend ratio (several actions multiply, cash adds).
- An undated split lands on the first bar d with `as_of <= d <= as_of + 365 days` whose raw
  move r is close to the implied move: `|log(m r)| < 0.25 |log m|`. This uses only the
  action and prices known at the close of d. For a 2:1 split this would also accept a
  plain -41% to -58% day; no 2:1 split is in the current data.
- A decision-21 break is stitched back only if an action lands on the break day and the
  adjusted return is within the 60% threshold; the later segment takes the earlier
  segment's name (the base symbol for a first break). Any other break stays cut with the
  store's names (`SYM#2`, ...). Segments come from all bars known by `end`, as in
  `store.load_bars`. First bar of a symbol: NaN `ret` and `oret`.
- No `actions.parquet`: the store's segments with plain price returns.

Real run: 780,036 bars, 328 symbols (TUBIG#2 is stitched into TUBIG), 232 bars adjusted
(229 with cash). Cash yield on ex-dates: median 1.8%, max 6.4%. Adjusted `ret` range:
-64% to +115% (the +115% is the SGP bad print below). Undated splits ECVC, LPC and SPM
found no matching move yet (not effective in the price data, which ends 2026-11-27).

**Check this one:** COL 60% stock dividend, ex 2026-10-19: raw close 1.55 to 1.30 (-16%),
so the adjusted return is +34%. A 60% stock dividend should take the price to about 0.97.
Either EDGE's ex-date is not the day the price adjusted, or EDGE's chart prices for COL
are partly adjusted. Not resolved; the planner may want to drop this row.

## Every decision-21 break

48 breaks: 1 explained, 47 unexplained. 45 of the unexplained are before EDGE's window
(2024-12); EGRN (2026-03-03, -77.5%) and MAH (2026-09-18, +94.6%) fall inside it but EDGE
has no par value, stock dividend or dividend row that explains them.

| symbol | day | raw move | store name | explained by |
|---|---|---|---|---|
| WEB | 2009-09-22 | +9900.0% | WEB#2 | unexplained |
| BCOR | 2009-09-30 | +65.8% | BCOR#2 | unexplained |
| AB | 2009-12-15 | +171.1% | AB#2 | unexplained |
| I | 2009-12-15 | +67.6% | I#2 | unexplained |
| APC | 2010-03-08 | +100.0% | APC#2 | unexplained |
| SEVN | 2010-03-31 | +91.0% | SEVN#2 | unexplained |
| BLOOM | 2010-04-29 | +93.8% | BLOOM#2 | unexplained |
| AGI | 2010-09-20 | +70.0% | AGI#2 | unexplained |
| DITO | 2010-09-20 | +11400.0% | DITO#2 | unexplained |
| FNI | 2010-09-20 | +77.3% | FNI#2 | unexplained |
| GERI | 2010-09-20 | +86.8% | GERI#2 | unexplained |
| SLI | 2010-09-20 | +174.7% | SLI#2 | unexplained |
| LODE | 2010-09-24 | -89.2% | LODE#2 | unexplained |
| MARC | 2010-10-12 | +9552.2% | MARC#2 | unexplained |
| SGP | 2010-11-18 | +84.0% | SGP#2 | unexplained |
| EG | 2010-12-28 | -68.5% | EG#2 | unexplained |
| AAA | 2011-03-11 | +103.3% | AAA#2 | unexplained |
| GREEN | 2011-07-07 | -88.9% | GREEN#2 | unexplained |
| OM | 2011-07-29 | +10900.0% | OM#2 | unexplained |
| PORT | 2011-10-03 | +125.0% | PORT#2 | unexplained |
| PORT | 2011-10-26 | -98.5% | PORT#3 | unexplained |
| EG | 2012-01-17 | -98.9% | EG#3 | unexplained |
| ACE | 2012-06-20 | -60.9% | ACE#2 | unexplained |
| CBC | 2012-09-05 | -90.0% | CBC#2 | unexplained |
| COSCO | 2013-05-14 | +10105.7% | COSCO#2 | unexplained |
| SCC | 2014-09-03 | -66.7% | SCC#2 | unexplained |
| DMC | 2014-10-14 | -79.9% | DMC#2 | unexplained |
| GREEN | 2014-10-30 | +8314.6% | GREEN#3 | unexplained |
| ATN | 2015-04-10 | -90.3% | ATN#2 | unexplained |
| BCOR | 2016-06-21 | -73.4% | BCOR#3 | unexplained |
| PRMX | 2016-08-17 | -80.8% | PRMX#2 | unexplained |
| APL | 2016-10-20 | -98.8% | APL#2 | unexplained |
| CAT | 2016-10-25 | -85.0% | CAT#2 | unexplained |
| FNI | 2016-11-15 | +188.5% | FNI#3 | unexplained |
| IMP | 2017-02-22 | -74.0% | IMP#2 | unexplained |
| SCC | 2017-09-13 | -74.5% | SCC#3 | unexplained |
| PAL | 2018-01-12 | +120.6% | PAL#2 | unexplained |
| TBGI | 2018-01-30 | -85.2% | TBGI#2 | unexplained |
| FB | 2018-04-05 | -89.0% | FB#2 | unexplained |
| GREEN | 2018-11-05 | +318.9% | GREEN#4 | unexplained |
| PA | 2019-12-04 | +17031.6% | PA#2 | unexplained |
| COL | 2021-01-12 | -89.7% | COL#2 | unexplained |
| SGP | 2021-11-10 | -96.8% | SGP#3 | unexplained |
| MRC | 2023-11-08 | +802.2% | MRC#2 | unexplained |
| LMG | 2024-02-19 | -91.7% | LMG#2 | unexplained |
| TUBIG | 2025-07-01 | -88.4% | TUBIG#2 | split 10:1 (par value change, C04509-2025), adjusted ret +16% |
| EGRN | 2026-03-03 | -77.5% | EGRN#2 | unexplained |
| MAH | 2026-09-18 | +94.6% | MAH#2 | unexplained |

## The 17 daily moves above +100% (docs/real-run-1.md)

All 17 are accounted for: 15 are decision-21 breaks (cut by the store; none explained by
an EDGE action because all are before EDGE's window), 2 are bad prints the next bar
reverses (kept, not cut; they remain as +105% and +115% returns).

| symbol | day | raw move | decision 21 | accounted for |
|---|---|---|---|---|
| WEB | 2009-09-22 | +9900% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| AB | 2009-12-15 | +171% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| DITO | 2010-09-20 | +11400% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| SLI | 2010-09-20 | +175% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| MARC | 2010-10-12 | +9552% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| LFM | 2011-02-14 | +105% | spike (bad print) | bad print: next bar reverses it; kept, store does not cut |
| AAA | 2011-03-11 | +103% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| SGP | 2011-06-03 | +115% | spike (bad print) | bad print: next bar reverses it; kept, store does not cut |
| OM | 2011-07-29 | +10900% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| PORT | 2011-10-03 | +125% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| COSCO | 2013-05-14 | +10106% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| GREEN | 2014-10-30 | +8315% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| FNI | 2016-11-15 | +188% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| PAL | 2018-01-12 | +121% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| GREEN | 2018-11-05 | +319% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| PA | 2019-12-04 | +17032% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |
| MRC | 2023-11-08 | +802% | break | decision-21 break, unexplained (pre-Dec-2024, outside EDGE's window): stays cut, new segment starts with NaN ret |

## Verified vs assumed

Verified by real requests: every endpoint and depth limit in the table above; the
templates and their row counts; the TUBIG, Seafront (SPM), FOOD, ECVC and LPC par value
documents (read by hand); the full fetch (284 companies, 0 failures).

Assumed, not verified:
- that EDGE's history limit is a retention policy, not a hidden parameter (tried
  `fromDate`, `pageNum`, `year`, wide `fromDate/toDate`; none returned older rows);
- that a bare number dividend rate is PHP per share;
- that EDGE chart prices are unadjusted (TUBIG's raw -88% on 2025-07-01 and MACAY's drop
  support it; COL above does not fit);
- the split placement rule (EDGE gives no effective date);
- rights offerings, property dividends and capital reductions are ignored: their value to
  holders is not in `ret`.

## What EDGE does not provide

- Dividends before about 2025-12 and disclosures before about 2024-12, which is most of
  the 2009-2026 sample. Dividend payers' total returns are understated by their yield
  before then (median 1.8% per payment in the recent data).
- Effective (ex) dates for splits and reverse splits.
- Delisted companies (as in docs/data-sources.md).
- Options: PSE's paid historical data, a terminal (Bloomberg or Refinitiv via a
  university), or hand-collected PSE circulars for the 47 unexplained breaks and the large
  payers. A hand file in the same schema with `source = "manual:<circular>"` could be
  merged into `actions.parquet`; not built here.
