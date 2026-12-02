# PSE dividend and split sources, 2011 to 2025

Checked 2026-12-03, web only. "Opened" = I fetched the page. "Snippet" = only seen in a search result. Nothing here reaches 2011 for free in a form I could confirm.

| Source | URL | What it has | How to get it | Cost | Terms (research use) | Earliest year seen | Status |
|---|---|---|---|---|---|---|---|
| Dividends.ph | https://dividends.ph/downloads | Cash and stock dividends, ex-date, record, pay date, amount. 2,090 rows since 2020, built from PSE Edge. Company count not stated. No splits seen. | One CSV, needs a confirmed email | Free | "Free to use with a link back to Dividends.ph" | 2020 (page text); SM page showed 2021 | Opened |
| Dividends.ph SM page | https://dividends.ph/company/SM/dividend-history | 7 rows for SM, ex-date and amount | Page per company | Free | No terms text seen | SM ex-date 2021-05-10, 4.25 | Opened |
| StockAnalysis | https://stockanalysis.com/quote/pse/SM/dividend/ | SM dividends with ex, record, pay date, amount. "Show More History" link and a Download button, formats unknown. Pro upgrade promoted. | Page per company | Free table, Pro price not seen | Not checked | 2022-05-10 visible; older possibly behind Pro | Opened |
| Simply Wall St | https://simplywall.st/stocks/ph/capital-goods/pse-sm/sm-investments-shares/dividend | Yearly dividend per share and "last ex-date" per year, not every payment | Page per company | Free view | Not checked | 2017 (ex-date 2017-05-08) | Opened |
| EODHD | https://eodhd.com/financial-apis/api-splits-dividends | PSE tickers listed (BPI.PSE, FPH.PSE and others). Splits and dividends in the EOD package. `date` field is the ex-date. Years of history for PSE not shown. | JSON or CSV API per ticker | Free plan = 1 year of history only. EOD package from $19.99/mo. Demo key covers only 7 tickers (SM.PSE call returned 403 for me) | Has an academic licensing page; contents not checked | Not checked | Opened (docs); API call blocked |
| Marketlog | https://www.marketlog.com/symbol/sm-xphs/dividends | Search snippet said SM dividends back to 2005, dates possibly pay dates | Page per company | Not checked | Not checked | 2005 per snippet only | Snippet (page 403) |
| Pesobility | https://www.pesobility.com/dividends/SM | Dividend list with ex-dates (snippet). Snippet amount for 2025 (Php2.00) conflicts with StockAnalysis (13.00), so check it. | Page per company | Not checked | Not checked | Not checked | Snippet (page 403) |
| AlphaSpread | https://www.alphaspread.com/security/xphs/sm/dividends | Has a PSE SM dividends page | Page per company | Not checked | Not checked | Not checked | Snippet (page 403) |
| Tiingo, FMP, Twelve Data, Alpha Vantage | not opened | No evidence of PSE coverage found | n/a | n/a | n/a | not checked | Not checked |
| PSE data products, pse.com.ph circulars, Investagrams, COL, Investing.com, Kaggle, Mendeley, Zenodo, SEC 17-A | not opened | Not checked | n/a | n/a | n/a | not checked | Not checked |

Notes
- Aggregators disagree on amounts (SM 2025: 13.00 vs 2.00). Any source needs a spot check against company disclosures.
- Dividends.ph and StockAnalysis both look derived from PSE Edge, so they likely share Edge's limits.
- No source seen lists stock splits as a separate table. Splits and stock dividends would need to be rebuilt from price series or EODHD.

## Recommendation
1. Best free route: Dividends.ph CSV for 2020 onward (email confirm, link back required); Simply Wall St per-year ex-dates for roughly 2017 onward as a cross-check. Neither reaches 2011.
2. Best paid route: EODHD EOD package ($19.99/mo), then pull `div` and `splits` for each `.PSE` ticker and look at how far back they go. Not verified for PSE depth, so test two or three tickers (SM, ALI, BPI) first, and email EODHD support about the academic licence.
3. A person must: confirm an email on Dividends.ph; sign up for EODHD (free key first, to test); and for 2011 to 2019, either email PSE for historical corporate action data or hand-collect from SEC Form 17-A and annual reports for gaps.
