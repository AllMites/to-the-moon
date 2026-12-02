# The daily paper ledger (`src/ttm/research/ledger.py`)

Paper only: nothing here places a real order (decision 30). One file `ledger/<day>.json` per trading day, hash-chained exactly as `ttm.portal.build.verify_chain` expects (sha256 of the entry without `hash`, canonical JSON; the first `prev_hash` is 64 zeros). `equity` and `bench_equity` are 1.0 on the first entry.

**Run:** `uv run python -m ttm.research.ledger [--day D] [--dry-run] [--ledger-dir ledger]`. Day defaults to the last trading day in the store. An existing entry for the day (or a later one) means nothing happens. `verify(ledger_dir)` re-hashes the whole chain and raises on a break; it runs before and after every write.

**Timing.** A day's `positions` are the shares held at that close; its `orders` are decided at that close and assumed filled at the NEXT trading day's open, with the cost from `ttm.truth.costs.cost_frac` (same as the court). Orders that cannot fill (no open price, no cash) are dropped and noted. Shares are valued at the day's close from the `purpose="live"` panel. PHP equity is `capital_php` times the normalized equity, so changing `capital_php` rescales without a jump in the normalized series.

**Corporate actions.** Splits and stock dividends with ex-date in (previous day, today] scale shares; cash dividends add cash. Only actions with `as_of <= day` count. EDGE gives about 12 months, so dividends and splits count only from the start of the ledger. A price break with no recorded action is carried across by rescaling shares to keep value, and the note says so.

**Missed days.** Each trading day since the last entry without a file gets a `gap` entry: equity and positions carried unchanged, no orders, note "missed run". The previous orders lapse. The next real day catches equity and benchmark up in one step.

**Control.** `run.paused`: status `paused`, positions carried, no new orders. `safety.kill`: status `killed`, orders sell everything, note "exit to index fund". Empty `book.strategies`: no positions, no orders, note "no strategies approved: holding cash; the comparison is against the index fund". Otherwise `book.targets` then `book.to_orders` with equity `capital_php * equity` and `min_order_value` from `config/fees.toml`.

**Safety trip.** Before writing, if drawdown from the peak reaches `safety.max_drawdown`, or the trailing 126-entry shortfall against the benchmark reaches `safety.max_gap_vs_benchmark`, the entry is `killed` (sell everything) and `safety.kill = true` is written to `control/factory.toml`. Both checks are skipped with an empty book (cash always trails a rising index). Un-killing is a human edit.

**Daily job:** `.github/workflows/ledger.yml` (weekdays 10:00 UTC): restore the data cache, fetch, benchmark, actions, ledger, portal, commit `ledger/`, `portal/index.html` and `control/factory.toml`. Raw prices are never committed; entries carry shares, weights and order values only.
