# Truth costs: spread and per-trade cost

Code: `src/ttm/truth/liquidity.py` (tick, board_lot, spread_estimate), `src/ttm/truth/costs.py` (cost_frac, round_trip). Tables: `config/pse_lots.toml` (UNVERIFIED).

## Estimator
Abdi and Ranaldo (2017), "A simple estimation of bid-ask spreads from daily close, high, and low prices", Review of Financial Studies 30(12). Citation recalled, not re-checked.
Two-day estimate at row t: `s2 = 4 (c[t-1] - eta[t-1]) (c[t-1] - eta[t])`, log prices, eta = mean of log high and log low.
Negative s2 set to 0, averaged over the trailing 21 bars of the name, square root; at least 5 pairs else floor. Floor tick/close, cap 0.10. Output is the full spread as a fraction of price.

## Cost
`cost_frac` = commission x (1 + VAT) + PSE fee + SCCP fee + sales tax (sells only) + spread / 2. Rates from `config/fees.toml` (still placeholders there). Minimum commission ignored. `round_trip` = buy + sell.

## Real numbers
Main store, days 2009-08-03 to 2022-12-29 (before the 2023 vault), 310 names that pass `store.classify`. Per name: median daily spread and median round-trip cost over its history; bucket value is the median across names. Names bucketed by their median daily traded value (PHP).

| median daily value | names | median spread | median round trip |
|---|---|---|---|
| above 5,000,000 | 76 | 1.41% | 2.10% |
| 1,000,000 to 5,000,000 | 54 | 1.84% | 2.53% |
| below 1,000,000 | 180 | 2.22% | 2.91% |

Fees alone (zero spread) round trip is about 0.69% at the placeholder rates, so the spread adds 1.4 to 2.2 points. Tick floor uses the unverified table.
