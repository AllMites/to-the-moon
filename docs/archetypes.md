# Archetype investors

Five long-only synthetic investors in `src/ttm/archetypes/`. Each implements `ttm.contracts.Policy`, has a frozen params dataclass (with a `seed` field) and a `Params.grid()` classmethod for sweeps. Policies see only the `history` passed in. `holdings` is read as shares per symbol. Decision weight is the target share of portfolio value after the trade.

Order sizing (decisions 12, 23): the engine ignores orders below `min_order_value` (`config/fees.toml`, 5,000 PHP). Archetypes read that value from the same config (`min_order_value` param overrides it; `None` = config) and never emit a buy or partial sell smaller than it, with a 10% margin because orders fill at the next open. Full exits (weight 0) are always allowed. Momentum, disposition and news also share a `tolerance` param (default 0.15): a name is traded only when its weight is off target by more than `tolerance` times the target. DCA and buy-and-hold never rebalance, so they have no `tolerance`.

Determinism: output depends only on params, seed and the call sequence. `DispositionSeller` and `BuyAndHold` keep internal state (entry prices, picked names), so use one instance per run.

## Citation status

Every citation below was recalled from memory. No source was opened in this lane. Status "recalled" means author, year, journal and the claim are what I believe; check volume and pages before they go in `paper/refs.bib`. Status "unverified" means a specific number or detail I am less sure of. Parameter ranges are design choices bracketing the literature, not estimates from it.

| Ref | Status |
|---|---|
| Odean (1998), "Are Investors Reluctant to Realize Their Losses?", J. Finance 53(5), 1775-1798 | recalled |
| Odean (1998) proportions of gains realized about 0.148 vs losses about 0.098 (ratio about 1.5) | unverified |
| Shefrin and Statman (1985), "The Disposition to Sell Winners Too Early and Ride Losers Too Long", J. Finance 40(3), 777-790 | recalled |
| Kahneman and Tversky (1979), "Prospect Theory: An Analysis of Decision under Risk", Econometrica 47(2), 263-291 | recalled |
| Jegadeesh and Titman (1993), "Returns to Buying Winners and Selling Losers", J. Finance 48(1), 65-91 | recalled |
| Formation 3 to 12 months, holding 3 to 12 months, in J-T 1993 | recalled |
| Skipping the most recent month (the 12-2 convention) | unverified (convention from later momentum factor work, not checked) |
| Barber and Odean (2000), "Trading Is Hazardous to Your Wealth", J. Finance 55(2), 773-806 | recalled |
| Barber and Odean (2008), "All That Glitters", Rev. Financial Studies 21(2), 785-818 | recalled |
| Tetlock (2007), "Giving Content to Investor Sentiment", J. Finance 62(3), 1139-1168 | recalled |
| Constantinides (1979), "A Note on the Suboptimality of Dollar-Cost Averaging as an Investment Policy", JFQA 14(2), 443-450 | recalled |
| Statman (1995), "A Behavioral Framework for Dollar-Cost Averaging", J. Portfolio Management 22(1), 70-78 | unverified |
| Benartzi and Thaler (2001), "Naive Diversification Strategies in Defined Contribution Saving Plans", AER 91(1), 79-98 | recalled |

## 1. Momentum chaser (`MomentumChaser`, `MomentumParams`)

Behavior: every `rebalance_every` trading days, ranks tradable names by return over `lookback` days ending `skip` days ago, holds the top `top_frac` (at least one) that have a positive return, equal weight capped at `max_weight`, sells names that drop out. Held names within `tolerance` of target are left alone. Between rebalances it holds. Seed breaks ranking ties only.

Grid: lookback 63, 126, 252; skip 0, 21; top_frac 0.1, 0.2, 0.33; rebalance_every 21, 63 (36 points).

Source: Jegadeesh and Titman (1993) for the winners-minus-losers rule and the 3 to 12 month windows. Retail chasing of recent winners is a behavioral reading of it, not a claim from that paper. The long-only top group drops the short leg.

## 2. Disposition-effect seller (`DispositionSeller`, `DispositionParams`)

Behavior: buys every name at equal weight (capped; skipped while the entry order would be below the minimum), then sells a full position once price is `gain_threshold` above its entry. Losers are held until a deep loss of `loss_threshold`. A sold name is not bought back for `cooldown_days`. Entry price is the close on the decision day. A price that is zero, negative or not finite is skipped (no decision, stored entry cleared) instead of crashing. Extra params: `tolerance` 0.15, `min_order_value` None.

Grid: gain_threshold 0.05, 0.10, 0.20; loss_threshold 0.30, 0.60, 0.90; cooldown_days 0, 30, 180 (27 points).

Source: Odean (1998), investors realize gains more readily than losses; Shefrin and Statman (1985) for the name and the mechanism. Prospect theory (Kahneman and Tversky 1979) is the usual explanation. The thresholds are not calibrated to the paper's proportions (ratio about 1.5, unverified); an asymmetric 0.10 versus 0.60 pair is a deliberately strong version so the archetype is distinguishable.

## 3. Dollar-cost averager (`DollarCostAverager`, `DCAParams`)

Behavior: on the first bar and every `interval` trading days (default 21, about monthly), contributes a fixed `contribution` in PHP (default 10,000; raised to the minimum order with margin if lower; capped by available cash). The amount goes to as many names as keep every order at or above the minimum, rotating through the names across periods. Never sells. A name above `max_weight` is left alone rather than trimmed.

Grid: interval 5, 21, 63; contribution 5,000, 10,000, 25,000 PHP (9 points). `cash_frac` was removed: a share of cash gave 80-420 PHP orders that the engine skipped.

Source: Constantinides (1979) shows it is suboptimal against a lump sum under standard assumptions; Statman (1995, unverified) gives the behavioral appeal. The simulator has no wage income, so the contribution is paid from the starting cash until it runs out.

## 4. Buy-and-hold (`BuyAndHold`, `BuyHoldParams`)

Behavior: on the first call, picks `n_names` names (0 means all) with a seeded random sample, buys them at equal weight once, and never trades again. Names are capped at what the minimum order allows (portfolio value / (min order * 1.1)).

Grid: n_names 0, 1, 5, 10; seed 0, 1, 2 (12 points).

Source: no single behavioral source. It is the passive baseline against active trading, per Barber and Odean (2000); the equal-weight rule echoes the 1/n heuristic in Benartzi and Thaler (2001).

## 5. News-reactor (`NewsReactor`, `NewsParams`)

Behavior: takes `news_signal(symbol, today) -> float` in [-1, 1] by constructor, with no dependency on the news lane. Signal at or above `buy_threshold` raises the position to `max_weight`; at or below `sell_threshold` exits; otherwise holds. NaN or None counts as 0. The signal must be built from news published by `today`; that is the caller's responsibility, and this policy cannot check it.

Grid: buy_threshold 0.1, 0.3, 0.5; sell_threshold -0.1, -0.3, -0.5 (9 points).

Source: Tetlock (2007) for media tone moving prices; Barber and Odean (2008) for retail buying attention-grabbing stocks. Neither fixes the thresholds. The feasibility doc (section 5) warns that sentiment alone may give no edge.

## Known limits

- Fills, fees and tax belong to the engine. Archetypes assume target weights are reachable.
- Entry price for the disposition seller is the decision-day close, not the engine's fill price.
- Equal-weight universes mean results depend on the stock list lane D provides.
