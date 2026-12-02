# The portfolio book

Code: `src/ttm/research/book.py`. Tests: `tests/research/test_book.py`.

The book turns the strategies Daniel approved (`book.strategies` in `control/factory.toml`,
each a trial id that passed the court) into one long-only paper portfolio.

**Rules, in order.**

1. Each strategy rebuilds its own target from its signal and the build settings it was
   judged with (`strategy_target`).
2. Equal risk: each strategy gets a share of the money in inverse proportion to how much its
   own net daily return moved over the last 126 trading days. The shares add up to 1. Until
   every strategy has 126 days of its own history, the shares are equal.
3. The shares times the strategy targets are added up per stock.
4. Caps: no stock above `portfolio.max_weight`, and no stock above
   `max_adv_frac * median daily traded value / capital_php` (we never own more than a small
   slice of what trades in a day). What the caps cut stays in cash. It is not handed to
   other stocks.
5. No borrowing, no shorting, no sizing learned from results.
6. No approved strategies: the book is all cash, and the daily ledger holds the index fund
   (FMETF) instead.

**Timing.** The weights decided at today's close use only data up to today and trade at
tomorrow's open. A test checks that cutting off later days never changes an earlier row.

**Orders** (`to_orders`). Shares to hold = weight times equity divided by price, rounded
down to whole board lots. An order is the change from what we hold. An order worth less
than `trading.min_order_value` in `config/fees.toml` is skipped (we keep what we hold),
except selling a whole position, which always goes through. This is the same rule the
replay engine uses. Sells are listed before buys. A stock with no price or no board lot
gets no order: we keep its shares and report its name in the third return value.

**Research views.** `backtest` simulates the combined book net of costs. `capacity_curve`
shows return, Sharpe and average cash at 100k, 500k and 5M PHP: more capital means
the capacity cap cuts more and more sits in cash. `register_book` records the book in the
trial registry as family `book`, scored with the court's own metrics. It counts as one more
trial in the luck correction, so combining strategies is not a free extra try.
