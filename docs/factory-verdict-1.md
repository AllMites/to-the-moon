Nothing passed: 0 of 149 tested strategy ideas survived the court.

# Factory verdict 1

## What was searched

We tested 149 versions of 16 kinds of stock-picking idea on Philippine Stock Exchange history from 2011 to 2022, plus pairs of ideas blended together (91 pairs). Each version buys the top fifth of stocks by its score, pays realistic trading costs, and is compared with simply holding the index fund. The list of versions was fixed before any result was seen. Data from 2023 on was kept sealed and not used.

Testing many ideas makes some look good by luck. Every score below is corrected for all 149 tries, not just the one shown.

## Result

- Ideas tested: 149
- Survived: 0
- Best score after correcting for luck: 0.00
- Search-level overfitting risk (PBO): 0.01. This is the chance that the version which looked best in one half of history does worse than the typical version in the other half; 0.5 or more means the ranking is mostly luck.

## What this means (planner's reading)

- Costs decide almost everything. The median version traded its whole book about 5.6 times a year; at roughly 2.5% per round trip on these names that is about 14% a year lost to costs, close to the median shortfall of 16%. Only 5 of 149 versions beat the index fund at all.
- The search did not fool itself (PBO 0.01). The ideas are not lucky noise that looks good; they are honestly bad after costs.
- The closest to useful: buying stocks near their 52-week high, rebalanced every quarter: +3.6% a year over the index fund overall, +4.6% a year against the real index fund from Dec 2013, positive in at least 3 of 4 periods and still positive on the most liquid names. Its luck-corrected score is still near zero, so this is a hint, not a result.
- Two handicaps make every number here too low: no dividends (decision 37) and an equal-weight book of mid-size names against a fund that holds the 30 largest.
- Next search (planned, decision 40): fewer trades. Slower rebalancing and longer holding, on the same families. It adds to the trial count, so it must clear a higher bar.

## Each kind of idea

### attention_fade

| | |
|---|---|
| Versions tried (variant x rebalance) | 2 |
| Best variant | attfade_5 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -22.8% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -35.7% |
| Same, Dec 2013 to 2022 (real index fund) | -19.0% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.00 |

### high_52w

| | |
|---|---|
| Versions tried (variant x rebalance) | 2 |
| Best variant | high52w_252 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | +3.6% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -1.4% |
| Same, Dec 2013 to 2022 (real index fund) | +4.6% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: could be luck (score after luck correction below 0.95) |
| Overfitting risk within this kind (PBO) | 0.20 |

### illiquidity

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | illiq_126 (rebalance every 21 trading days) |
| Net gain over the index fund, per year | -10.3% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -29.7% |
| Same, Dec 2013 to 2022 (real index fund) | -5.3% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.77 |

### lottery_avoid

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | lottery_63 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -7.6% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -8.9% |
| Same, Dec 2013 to 2022 (real index fund) | -7.2% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.16 |

### low_beta

| | |
|---|---|
| Versions tried (variant x rebalance) | 2 |
| Best variant | lowbeta_252 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -10.0% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -24.6% |
| Same, Dec 2013 to 2022 (real index fund) | -7.0% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.12 |

### low_vol

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | lowvol_63 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -5.0% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -4.2% |
| Same, Dec 2013 to 2022 (real index fund) | -5.2% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.09 |

### macro_tilt

| | |
|---|---|
| Versions tried (variant x rebalance) | 8 |
| Best variant | macro_tilt_sp500_252_63 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -10.8% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -6.9% |
| Same, Dec 2013 to 2022 (real index fund) | -11.9% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.18 |

### momentum

| | |
|---|---|
| Versions tried (variant x rebalance) | 12 |
| Best variant | mom_63_0 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | +2.9% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | +0.5% |
| Same, Dec 2013 to 2022 (real index fund) | +3.6% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: could be luck (score after luck correction below 0.95) |
| Overfitting risk within this kind (PBO) | 0.00 |

### news_tilt

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | news_tilt_7_252 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -7.5% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | n/a |
| Same, Dec 2013 to 2022 (real index fund) | -7.5% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.01 |

### rate_sensitivity

| | |
|---|---|
| Versions tried (variant x rebalance) | 2 |
| Best variant | rate_sensitivity_504 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -10.8% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -22.2% |
| Same, Dec 2013 to 2022 (real index fund) | -7.9% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.48 |

### reversal

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | rev_5 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -19.3% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -33.9% |
| Same, Dec 2013 to 2022 (real index fund) | -15.1% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.03 |

### same_month

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | samemonth_5 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -18.4% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -49.1% |
| Same, Dec 2013 to 2022 (real index fund) | -15.4% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.00 |

### sell_in_may

| | |
|---|---|
| Versions tried (variant x rebalance) | 1 |
| Best variant | sell_in_may (rebalance every 21 trading days) |
| Net gain over the index fund, per year | -4.5% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -3.4% |
| Same, Dec 2013 to 2022 (real index fund) | -4.8% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |

### trend

| | |
|---|---|
| Versions tried (variant x rebalance) | 2 |
| Best variant | trend_200 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -3.1% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -20.7% |
| Same, Dec 2013 to 2022 (real index fund) | +0.8% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.43 |

### turn_of_month

| | |
|---|---|
| Versions tried (variant x rebalance) | 1 |
| Best variant | turn_of_month (rebalance every 1 trading day) |
| Net gain over the index fund, per year | -28.9% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -43.5% |
| Same, Dec 2013 to 2022 (real index fund) | -24.7% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |

### us_lead

| | |
|---|---|
| Versions tried (variant x rebalance) | 2 |
| Best variant | us_lead_252 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | -12.3% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -17.7% |
| Same, Dec 2013 to 2022 (real index fund) | -10.8% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.00 |

## Blended pairs

None of the 91 pairs passed. The best was combo(high52w_252+trend_200) (+3.0% a year, score 0.00).

## Early years versus later years

Before December 2013 there was no index fund to compare with, so a stand-in was used. The two periods are shown apart.

| | 2011 to Nov 2013 (stand-in) | Dec 2013 to 2022 (index fund) |
|---|---|---|
| Median net gain per year, all versions | -24.5% | -13.7% |
| Versions ahead of the benchmark | 1 of 132 | 7 of 149 |

## Standing caveats

- Survivors only: the price source has no delisted companies, so every result here is flattered by leaving out the firms that failed.
- The board-lot and tick-size table (config/pse_lots.toml) is unverified.
- Trading fees (config/fees.toml) are placeholders until a person confirms them.
- Before 2013-12-02 the index fund did not exist; results there are measured against a home-made stand-in that strays from the real fund by about 9% a year (decision 35).
- The minimum commission per trade is ignored: the simulated book holds fractions of shares.
