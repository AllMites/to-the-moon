# Macro and news signals (lane S3)

Code: `src/ttm/research/signals/macro.py`, `news.py`. Each module exposes `grid()`. Citations are marked "recalled" (from memory, not re-read) or "unverified".

A market-wide number cannot rank stocks, so every family ranks names by their trailing beta to a factor's daily change (cumulative-sum rolling regression, about 0.1 s on 3,114 x 310), multiplied by the sign of the factor's recent direction. Timing: `panel.macro[name][t]` is the value known at the close of days[t]; nothing is shifted back. NaN where `panel.listed` is False, where the beta window has fewer than a quarter of its observations, where the factor is flat in the window, and where the trend sign is zero (no view).

## What the news store supports

`<data root>/news.parquet` (decision 25) has `published_at, source, tone, goldstein, themes`. Rows are Philippines-located GDELT 2 GKG items; there is no per-symbol tag, so per-symbol tone (`news_tone`) is not possible. The store is market-wide only, so the family is `news_tilt`. Rules reused from `features/build.py`: cutoff 08:00 UTC on the decision day (decision 26), coverage from 2015-02-19 (decision 17). A window that starts before coverage is NaN: here both the `window` days and the `window` days before them must lie inside coverage, and the beta needs at least a quarter of `beta_window` days of paired data. Without a news file `scores` returns all NaN and logs one warning. The real store is a thin daily sample (3 slots a day), so tone is noisy.

Daily tone = mean tone of items in (cutoff of previous panel day, cutoff of day t]. Trend = mean tone over the last `window` days minus the mean over the `window` days before.

## Families

| Family (variants) | Claim | Mechanism | Source | Why it may fail at about 1.2% round trip |
|---|---|---|---|---|
| `macro_tilt` factor in PHP_USD, OIL_BRENT, VIX, SP500; beta 252, trend 63 (4) | Names most sensitive to a trending factor are the ones to hold | beta to factor log change x sign of factor change over 63 days | Chen-Roll-Ross 1986 factor exposure (recalled); PSE evidence unverified | Betas of thin, stale-priced names are noise; the sign flips and the book churns |
| `rate_sensitivity` beta 504 (1) | After a BSP rate move, high rate-beta names follow its direction | beta to daily BSP_RATE change x sign of the latest move; NaN if no move in 504 days | Flannery-James 1984 (recalled); PSE unverified | Few dozen rate moves in the sample; betas noisy, signal rarely changes |
| `us_lead` beta 252 (1) | Manila follows New York with a lag | beta to the previous S&P 500 daily return x latest S&P 500 return at t | lead-lag diffusion studies (recalled, unverified) | The lead is gone by the next open; daily flips mean high turnover |
| `news_tilt` window 7, 30; beta 252 (2) | Names that rise with market tone win when tone improves | beta to daily change in GDELT tone x sign of tone trend | Tetlock 2007 media tone (recalled); GDELT for PSE unverified | Thin 3-slot sample makes tone changes noise; frequent sign flips become 1.2% losses |

Total 8 variants. Deviations from the lane brief: `rate_sensitivity` takes its sign from the latest rate move (the rate rarely moves inside a 63-day trend window); `news_tone` is not built because the store carries no symbol tag.
