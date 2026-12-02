"""Frozen contracts for track 2 (research factory). Lanes import these; never edit.

Spec: docs/prd-research-factory.md. Timing rule used everywhere:
row t of any [T, N] array is known at the CLOSE of days[t]; a target weight in row t
is traded at the OPEN of days[t + 1]. Nothing in row t may depend on rows > t.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Protocol

import numpy as np

# Decision 33: data from this day on is sealed for research until the search is frozen.
VAULT_START = date(2023, 1, 1)
RESEARCH_START = date(2011, 1, 3)   # decision 34: EDGE bars are sparse before 2011

# Files other lanes produce under `<data root>/truth/` (all point-in-time via as_of).
TRUTH_DIR = "truth"
ACTIONS = "actions.parquet"      # symbol, ex_date, kind, ratio, cash, as_of, source
#   kind: "split" (ratio = new shares per old), "stock_div" (ratio = extra shares per old,
#   e.g. 0.2), "cash_div" (cash = PHP per share), "rename" (ratio = 1). as_of = date public.
BENCHMARK = "benchmark.parquet"  # day, ret, level, source   (total return, daily)
LIQUIDITY = "liquidity.parquet"  # symbol, day, spread, board_lot
#   spread = estimated FULL bid-ask spread as a fraction of price, using data <= day.
TRIALS_DIR = "trials"            # one JSON per trial, append only


class VaultSealed(RuntimeError):
    """Raised when research code asks for data on or after VAULT_START."""


@dataclass(frozen=True)
class Panel:
    """Dense daily panel. Arrays are [T, N] float64 unless noted; NaN = not available."""
    days: tuple[date, ...]
    symbols: tuple[str, ...]
    open: np.ndarray
    close: np.ndarray        # raw traded close; NaN when the name had no bar that day
    value: np.ndarray        # traded value in PHP; NaN when no bar
    ret: np.ndarray          # close-to-close TOTAL return (dividends and splits handled
    #                          once the truth layer is merged); 0 on no-trade days while
    #                          listed; NaN before the first bar and after the last
    oret: np.ndarray         # open-to-open total return on the same basis:
    #                          oret[t] = open[t] / open[t-1] - 1 (last known open if no bar)
    med_value: np.ndarray    # trailing 126-bar median traded value, data <= t
    spread: np.ndarray       # estimated full spread fraction, data <= t
    board_lot: np.ndarray    # shares per board lot at close[t]
    listed: np.ndarray       # bool [T, N]: at or after the first bar, not after the last
    bench_ret: np.ndarray    # [T] benchmark total return, close to close
    macro: dict[str, np.ndarray] = field(default_factory=dict)   # name -> [T], as known at t
    extra: dict[str, np.ndarray] = field(default_factory=dict)   # name -> [T, N] or [T]

    def upto(self, t: int) -> Panel:
        """Rows 0..t inclusive. Used by the truncation test for look-ahead."""
        s = slice(0, t + 1)
        cut = {k: v[s] for k, v in vars(self).items() if isinstance(v, np.ndarray)}
        return Panel(days=self.days[s], symbols=self.symbols,
                     macro={k: v[s] for k, v in self.macro.items()},
                     extra={k: v[s] for k, v in self.extra.items()}, **cut)


class Signal(Protocol):
    """One strategy idea as a score. Higher score = more attractive to hold. NaN = no view.

    scores(panel) returns [T, N]. Row t must use panel rows <= t only: the court checks
    scores(panel.upto(t))[t] == scores(panel)[t] at random t and rejects a mismatch.
    """
    family: str   # e.g. "momentum"
    name: str     # unique for these params, e.g. "mom_252_21"

    def params(self) -> dict: ...

    def scores(self, panel: Panel) -> np.ndarray: ...


@dataclass(frozen=True)
class BuildSpec:
    """How a score becomes a long-only book. Defaults = PRD section 4."""
    top_frac: float = 0.2             # hold the top share of scored, tradable names
    min_names: int = 5
    rebalance_every: int = 21         # trading days
    min_med_value: float = 1_000_000  # PHP; tradable = listed and med_value >= this
    max_weight: float = 0.15
    capital: float = 500_000          # PHP, for capacity and board lots
    max_adv_frac: float = 0.05        # position <= this share of med_value


@dataclass(frozen=True)
class Verdict:
    """What the court returns. All returns net of costs unless named gross."""
    n_days: int
    ann_ret: float
    ann_excess: float          # vs benchmark
    sharpe: float              # of daily excess returns, annualized
    max_drawdown: float
    turnover: float            # one-way, per year
    deflated_sharpe_p: float   # P(true Sharpe > 0) after the trial-count correction
    pbo: float | None          # probability of backtest overfitting (search level; may be None)
    subperiods_positive: int   # of 4 equal sub-periods with positive net excess
    holds_liquid: bool         # net excess still positive with min_med_value = 5,000,000
    lookahead_ok: bool         # truncation test passed
    passed: bool               # the PRD pass rule, all of the above


@dataclass(frozen=True)
class Trial:
    """One registry record. trial_id = sha1 of family, name, params, spec, window."""
    trial_id: str
    family: str
    name: str
    params: dict
    spec: dict
    start: str
    end: str
    purpose: str               # "research" | "vault" | "live"
    idea: str | None           # control/ideas/<file> this trial tests, if any
    verdict: dict
    created_at: str            # UTC ISO

    def to_json(self) -> dict:
        return asdict(self)
