# Price, volume and calendar signals (lane S1)

Code: `src/ttm/research/signals/price.py` (18 variants), `calendar.py` (4 variants).
Every score is built from `panel.ret` (total return), higher = hold, NaN = no view, NaN where
not listed. A window needs every return in it to be finite, so a name with a short history
gets no view. All citations are recalled from memory and unverified.

| Family | Variants | Claim | Mechanism | Source (recalled, unverified) | Why it may fail here (1.2% round trip) |
|---|---|---|---|---|---|
| momentum | lookback 63/126/252 x skip 0/21 (6) | Past winners keep winning | Under-reaction to news; skip drops the 1-month reversal | Jegadeesh and Titman 1993 | Winners are often illiquid, and paper gains cost 1.2% to trade |
| reversal | 5, 21 (2) | Recent losers bounce | Liquidity demand moves price off value, then it reverts | Jegadeesh 1990; Lehmann 1990 | Bounce is smaller than the spread; turnover is high |
| low_vol | 63, 252 (2) | Calm stocks beat wild ones | Lottery demand and leverage limits overprice risk | Ang, Hodrick, Xing, Zhang 2006 | Calm names are thin and stale-priced; low vol is an artefact |
| low_beta | 252 (1) | Low beta earns more per unit risk | Leverage-constrained investors bid up high beta | Frazzini and Pedersen 2014 | Low beta in a thin market is infrequent trading |
| high_52w | 252 (1) | Stocks near their high keep rising | Anchoring on the high slows the bid through it | George and Hwang 2004 | Re-buys momentum; crowded breakouts reverse fast |
| illiquidity | 63, 126 (2) | Illiquid names pay a premium (Amihud) | Compensation for price impact | Amihud 2002 | The premium is the spread; the picks cost most to trade |
| lottery_avoid | 21, 63 (2) | Avoid names with a jackpot day | Gamblers overpay for the max-return tail | Bali, Cakici, Whitelaw 2011 | Daily price limits cap the max, so little spread in the score |
| attention_fade | 5 (1) | Fade attention spikes | Retail buys what grabs attention, then it fades | Barber and Odean 2008 | High volume can be real news; the fade skips real winners |
| trend | 200 (1) | Uptrends persist | Gradual information flow, herding | Brock, Lakonishok, LeBaron 1992; Faber 2007 | Choppy small market whipsaws; costs paid on every flip |
| same_month | k = 3, 5 (2) | A name repeats its calendar-month return | Recurring flows (bonuses, dividends, tax, funds) | Heston and Sadka 2008 | 3 to 5 samples per name is mostly noise |
| turn_of_month | 1 | Prices rise around the month turn | Salary and fund inflows | Ariel 1987; Lakonishok and Smidt 1988 | In and out every month: 12 round trips a year at 1.2% |
| sell_in_may | 1 | Nov to Apr beats May to Oct | Seasonal risk appetite (Halloween effect) | Bouman and Jacobsen 2002 | A few bull summers dominate; half the year in cash trails the index |

## Rules worth knowing

- momentum: return from close[t-lookback] to close[t-skip]; name `mom_<lookback>_<skip>`.
- illiquidity: mean of |ret| / value x 1e6 over days with value > 0; needs at least half the window.
- attention_fade: 5-day mean of traded value (no bar = 0) over `med_value`, negated.
- calendar rules use the next calendar weekday after `days[t]` as the next trading day (holidays are not known in advance), so no future row is read.
- same_month: month return = compounded daily returns, counted if the name has returns on 80% of that month's days; needs at least 2 past years of the 3 or 5; only earlier years' months are used.
- turn_of_month: scored when the next weekday is the last weekday of its month or one of the first 3 weekdays of a month; NaN (cash) otherwise.
- sell_in_may: scored when the next weekday falls in Nov, Dec, Jan, Feb, Mar or Apr.
