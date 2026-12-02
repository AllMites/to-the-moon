# The court

`ttm.research.court.judge(signal, panel, spec)` is the one function every strategy idea must pass. It returns a `Verdict` and appends a trial to the registry, pass or fail. Code: `src/ttm/research/{build,sim,stats,registry,court}.py`. Tests: `tests/research/test_court*.py`.

Citation status: "recalled" means written from memory of the paper. Review check (not against the PDFs, which were not reachable): the DSR and PSR formulas below match a secondary write-up of Bailey and Lopez de Prado (quantt.co.uk, "Deflated Sharpe ratio") term for term, including Pearson (not excess) kurtosis, the Euler-Mascheroni term in SR0, and Sharpes at the sampling frequency (the code converts the annualized trial variance to per-day by dividing by 252). The PBO procedure (best in-sample trial, out-of-sample relative rank over K + 1, logit, PBO = share of logits <= 0) matches the CRAN `pbo` package docs and the fynance implementation; tie handling differs (here ties rank high, there average rank), which is immaterial for continuous Sharpes.

## Steps

1. **Sealed data.** A panel whose last day is on or after `VAULT_START` (2023-01-01) raises `VaultSealed` unless `purpose` is `"vault"` or `"live"`. A `"vault"` or `"live"` run on a panel that ends before `VAULT_START` raises `ValueError`, so research trials cannot be kept out of the deflation count by their label. Nothing is registered in either case.
2. **Truncation test.** At 5 rows drawn with a seed from the trial id, `scores(panel.upto(t))[t]` must equal `scores(panel)[t]` (relative tolerance 1e-9, NaN equal to NaN, shape `[t+1, N]`). Rows are drawn from the rebalance rows, because those are the only rows whose scores reach a trade; a leak on every rebalance row is caught for certain. A mismatch sets `lookahead_ok = False` and `passed = False`; the trial is still registered. The signal sees read-only array views, so it cannot write into the panel.
3. **Build** (`build.weights`). Eligible at row t: `listed`, `med_value >= min_med_value`, finite score. Rebalance rows: every `rebalance_every` rows from the first row with at least `min_names` eligible. On those rows hold the top `k = min(max(ceil(top_frac * eligible), min_names), eligible)` names, weight `min(1/k, max_weight, max_adv_frac * med_value / capital)`. What the caps cut stays in cash. Between rebalances the target is unchanged, except a name that stops being listed goes to 0 until the next rebalance. Ties: column order. Row t uses rows <= t only (tested).
4. **Simulate** (`sim.run`). Target row t trades at the open of row t+1. `net[s]` is the return from open s-1 to open s, so it depends on targets up to row s-2 (tested). Holdings drift with `oret`, cash earns 0, a NaN return on a held name counts as 0. The book trades to the full target only on rows where the target changed. Cost of a trade = traded weight times `cost_fn(side, spread)`, charged in the first row after the trade: `net = (1 + gross)(1 - cost) - 1`. Default `cost_fn`: commission x (1 + VAT) + PSE fee + SCCP fee (+ sales tax on sells) + half of `panel.spread` at the decision row, all rates from `config/fees.toml`. `cost_fn` is injectable (lane T3 ships the real one); `judge` always uses the default, so a caller cannot judge with zero costs.
5. **Metrics** on rows from the first exposed row to the end. Then the liquid rerun with `min_med_value = 5,000,000`, the deflated Sharpe, the verdict, and registration.

## Formulas

All Sharpes are of daily **net excess** returns `x = net - bench` (bench NaN counts as 0).

- **Sharpe** = mean(x) / sd(x, ddof 1) x sqrt(252).
- **ann_excess** = mean(x) x 252 (arithmetic). **ann_ret** = compounded growth of `net`, annualized.
- **max_drawdown** = largest fall of the compounded `net` curve from its running peak, as a positive fraction.
- **turnover** = sum over trades of (buys + sells) / 2, divided by years. One-way, per year.
- **subperiods_positive** = how many of 4 equal consecutive slices of x have a positive sum.
- **Deflated Sharpe ratio** (Bailey and Lopez de Prado 2014, "The Deflated Sharpe Ratio", J. Portfolio Management; recalled). Per-day Sharpe `SR`, `T` days, skew `g3`, kurtosis `g4` (not excess), `N` trials, `V` = variance of the trials' per-day Sharpes (annualized / 252):
  `SR0 = sqrt(V) * ((1 - gamma) * Z^-1(1 - 1/N) + gamma * Z^-1(1 - 1/(N e)))`, gamma = 0.5772 (Euler).
  `DSR = Z((SR - SR0) * sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2))`.
  `N` and `V` come from every registered **research** trial plus this one (counted once if it is a re-run). With N = 1 this is the probabilistic Sharpe ratio (Bailey and Lopez de Prado 2012; recalled).
- **PBO** by CSCV (Bailey, Borwein, Lopez de Prado, Zhu 2017, "The Probability of Backtest Overfitting", J. Computational Finance; recalled). Rows of the `[T, K]` matrix of trial excess returns split into 16 blocks. For each of the C(16, 8) = 12,870 half/half splits: pick the trial with the best in-sample Sharpe, find its out-of-sample relative rank `w = rank / (K + 1)`, and `PBO = share of splits with log(w / (1 - w)) <= 0`. Search level only: `court.search_pbo(trial_ids)`. Per trial `pbo` is None. One sample of pure noise gives PBO anywhere from about 0.05 to 0.85, so read it across a whole search, not as a precise number.
- **Stationary bootstrap** (Politis and Romano 1994, JASA; recalled). Resample x in blocks of geometric length, mean 21 days, 500 draws; 95% interval of mean x 252. Stored in the trial record under `verdict.extra.ann_excess_ci95` (the frozen `Verdict` has no field for it).

## Pass rule

`passed = lookahead_ok and deflated_sharpe_p >= 0.95 and subperiods_positive >= 3 and holds_liquid and ann_excess > 0`, where `holds_liquid` = annualized net excess still > 0 when only names with `med_value >= 5,000,000` are eligible.

The PRD pass rule also asks for PBO < 0.5. PBO is a property of a search, not of one trial, so it is not in `passed`; the search runner (lane SR) must apply `search_pbo` to each family's sweep.

## Registry

`<data root>/trials/<trial_id>.json` (a `Trial`) and `<trial_id>.npy` (daily net excess over all panel rows, NaN before the book is invested). `trial_id` = sha1 of canonical JSON of family, name, params, spec, start, end. The `.npy` is written first, the JSON last with exclusive create, so a trial exists once its JSON exists and an existing JSON is never rewritten; registering the same id again returns the id and changes nothing. Readers: `all_trials`, `count`, `sharpes`, `returns_matrix`, `get`.

## Measured (tests/research, synthetic 1,500 days x 60 names)

- 200 pure-noise signals with default costs: 0 pass (costs alone sink them, about -16%/yr).
- 200 pure-noise signals with costs set to zero: 0 pass; 0 reach DSR >= 0.95. Undeflated (N = 1) the same noise reaches PSR >= 0.95 in 5 to 21 of 200 depending on the panel, because all of them share one realized panel.
- Planted edge `oret[s] += 0.001 * z[s-1]` (z persistent, unit variance, half-life 60 days): about 27%/yr net excess, Sharpe 3.0, passes after the 200 noise trials are registered. Half that edge (about 12%/yr, Sharpe 1.3) passes alone but fails after the 200 noise trials: deflation bites.
- A signal scoring with the return it will earn (`oret[t+2]`) makes about 22%/yr with DSR near 1 and is rejected by the truncation test.
- One `judge` on a 3,100 x 310 panel: about 0.15 s (real research panel, 3,114 x 310: 0.13 to 0.15 s).

## Known limits

- The book earns open to open; the benchmark is close to close. The two series are offset by part of a day.
- A NaN benchmark day counts as 0 excess for the benchmark.
- Timing is pinned by a hand-computed 8-row round trip (exact net per row, buy and sell cost on the right rows with the decision-row spread, sales tax on the sell, turnover) and by a peek test: scoring with `oret[t+1]` earns no excess before costs, scoring with `oret[t+2]` earns hundreds of percent.
- A name that is `listed` but has had no bar for up to 20 days (panel STALE_DAYS) can be bought or sold at its last known open, a price nobody could trade at.
- Delisting: the target drops the name, and the book sells it at the last known open. Real delistings can be worse.
- On a delisting row the whole book is traded back to target, resetting drift in the other names (small extra cost).
- Costs are linear: the commission minimum and board lots are ignored (the book is fractional). Capacity is the `max_adv_frac` cap only; no price impact beyond half the spread.
- The truncation test samples 5 rows. A leak on a minority of rebalance rows can slip through, and the rows are reproducible from the trial id, so a signal written to dodge them could. It catches honest mistakes, not a determined adversary; review is still needed.
- The deflation uses the number of registered trials. Correlated trials (parameter neighbours) overstate the effective N, which makes the court stricter, not looser. Trials run with `register=False` or into another root are not counted: always judge real searches into the main registry.
- `sharpes()` reads every trial JSON on each `judge`; fine to tens of thousands of trials, then it wants an index.
