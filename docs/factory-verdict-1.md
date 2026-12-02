Nothing passed: 0 of 205 tested strategy ideas survived the court.

# Factory verdict 1

## What was searched

We tested 205 versions of 16 kinds of stock-picking idea on Philippine Stock Exchange history from 2011 to 2022, plus pairs of ideas blended together (91 pairs). Each version buys the top fifth of stocks by its score, pays realistic trading costs, and is compared with simply holding the index fund. The list of versions was fixed before any result was seen. Data from 2023 on was kept sealed and not used.

Testing many ideas makes some look good by luck. Every score below is corrected for all 205 tries, not just the one shown.

## Result

- Ideas tested: 205
- Survived: 0
- Best score after correcting for luck: 0.01
- Search-level overfitting risk (PBO): 0.12. This is the chance that the version which looked best in one half of history does worse than the typical version in the other half; 0.5 or more means the ranking is mostly luck.

## What this means (planner's reading)

Two fixed searches ran: search 1 (149 versions, monthly and quarterly trading, single ideas and pairs) and search 2 (56 versions, the same single ideas traded every half year and every year). Every score is corrected for all 205.

- Costs decided search 1. The median version traded its whole book about 5.6 times a year; at roughly 2.5% a round trip on these names that is about 14% a year, close to the median shortfall of 16%. Only 5 of 149 beat the index fund at all.
- Trading less helped but did not create an edge. In search 2 the losses shrink, yet nothing is both better than the index fund and stable across periods.
- The search did not fool itself (overfitting risk 0.12). The ideas are honestly weak after costs, not lucky noise.
- The most persistent hint: buying stocks near their 52-week high. Quarterly: +3.6% a year over the index fund, +4.6% a year against the real index fund from Dec 2013, positive in 3 of 4 periods, still positive on the most liquid names. Yearly: +3.1%. Its luck-corrected score is near zero, so it is a hint, not a result.
- Two handicaps push every number down: no dividends (decision 37) and an equal-weight book of mid-size names against a fund holding the 30 largest.
- Honest bottom line: on free PSE data, with real costs, none of these 16 textbook ideas beats simply holding the index fund. The useful next steps change the data or the trading, not the number of ideas: dividend history (blocked on data), a hold-until-it-drops-out rule that trades only names that leave the top group, and ideas from company filings.

## Each kind of idea

### attention_fade

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | attfade_5 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | -2.0% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -8.0% |
| Same, Dec 2013 to 2022 (real index fund) | -0.3% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.00 |

### high_52w

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | high52w_252 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | +3.6% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -1.4% |
| Same, Dec 2013 to 2022 (real index fund) | +4.6% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: could be luck (score after luck correction below 0.95) |
| Overfitting risk within this kind (PBO) | 0.34 |

### illiquidity

| | |
|---|---|
| Versions tried (variant x rebalance) | 8 |
| Best variant | illiq_126 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | -1.8% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -10.9% |
| Same, Dec 2013 to 2022 (real index fund) | +0.5% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.05 |

### lottery_avoid

| | |
|---|---|
| Versions tried (variant x rebalance) | 8 |
| Best variant | lottery_63 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | -3.2% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -5.3% |
| Same, Dec 2013 to 2022 (real index fund) | -2.6% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.15 |

### low_beta

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | lowbeta_252 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | -9.1% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -29.4% |
| Same, Dec 2013 to 2022 (real index fund) | -5.0% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.42 |

### low_vol

| | |
|---|---|
| Versions tried (variant x rebalance) | 8 |
| Best variant | lowvol_63 (rebalance every 126 trading days) |
| Net gain over the index fund, per year | -4.4% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -10.5% |
| Same, Dec 2013 to 2022 (real index fund) | -2.7% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.45 |

### macro_tilt

| | |
|---|---|
| Versions tried (variant x rebalance) | 16 |
| Best variant | macro_tilt_sp500_252_63 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | -4.9% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -10.9% |
| Same, Dec 2013 to 2022 (real index fund) | -3.2% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.14 |

### momentum

| | |
|---|---|
| Versions tried (variant x rebalance) | 24 |
| Best variant | mom_63_0 (rebalance every 63 trading days) |
| Net gain over the index fund, per year | +2.9% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | +0.5% |
| Same, Dec 2013 to 2022 (real index fund) | +3.6% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: could be luck (score after luck correction below 0.95) |
| Overfitting risk within this kind (PBO) | 0.05 |

### news_tilt

| | |
|---|---|
| Versions tried (variant x rebalance) | 8 |
| Best variant | news_tilt_7_252 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | +6.1% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | n/a |
| Same, Dec 2013 to 2022 (real index fund) | +6.1% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.01 |
| Verdict | FAIL: could be luck (score after luck correction below 0.95) |
| Overfitting risk within this kind (PBO) | 0.20 |

### rate_sensitivity

| | |
|---|---|
| Versions tried (variant x rebalance) | 4 |
| Best variant | rate_sensitivity_504 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | -4.2% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -12.8% |
| Same, Dec 2013 to 2022 (real index fund) | -2.0% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.03 |

### reversal

| | |
|---|---|
| Versions tried (variant x rebalance) | 8 |
| Best variant | rev_5 (rebalance every 126 trading days) |
| Net gain over the index fund, per year | -4.8% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -8.3% |
| Same, Dec 2013 to 2022 (real index fund) | -3.7% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.00 |

### same_month

| | |
|---|---|
| Versions tried (variant x rebalance) | 8 |
| Best variant | samemonth_5 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | -4.3% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -38.0% |
| Same, Dec 2013 to 2022 (real index fund) | -0.9% |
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
| Versions tried (variant x rebalance) | 4 |
| Best variant | trend_200 (rebalance every 126 trading days) |
| Net gain over the index fund, per year | -1.5% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -17.2% |
| Same, Dec 2013 to 2022 (real index fund) | +2.0% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.13 |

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
| Versions tried (variant x rebalance) | 4 |
| Best variant | us_lead_252 (rebalance every 252 trading days) |
| Net gain over the index fund, per year | -5.8% |
| Same, 2011 to Nov 2013 (stand-in benchmark) | -15.0% |
| Same, Dec 2013 to 2022 (real index fund) | -3.1% |
| Score after correcting for luck (0 to 1, pass at 0.95) | 0.00 |
| Verdict | FAIL: lost to the index fund after costs |
| Overfitting risk within this kind (PBO) | 0.06 |

## Blended pairs

None of the 91 pairs passed. The best was combo(high52w_252+trend_200) (+3.0% a year, score 0.00).

## Early years versus later years

Before December 2013 there was no index fund to compare with, so a stand-in was used. The two periods are shown apart.

| | 2011 to Nov 2013 (stand-in) | Dec 2013 to 2022 (index fund) |
|---|---|---|
| Median net gain per year, all versions | -23.1% | -9.5% |
| Versions ahead of the benchmark | 2 of 184 | 16 of 205 |

## Standing caveats

- Survivors only: the price source has no delisted companies, so every result here is flattered by leaving out the firms that failed.
- The board-lot and tick-size table (config/pse_lots.toml) is unverified.
- Trading fees (config/fees.toml) are placeholders until a person confirms them.
- Before 2013-12-02 the index fund did not exist; results there are measured against a home-made stand-in that strays from the real fund by about 9% a year (decision 35).
- The minimum commission per trade is ignored: the simulated book holds fractions of shares.
