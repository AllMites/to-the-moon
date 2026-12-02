"""Vectorized long-only book simulator. See docs/court.md.

Timing: target row t (known at close t) trades at the OPEN of row t+1. The book then earns
panel.oret (open to open). Daily arrays are aligned to panel rows: net[s] is the return
from open s-1 to open s, so it can depend on targets up to row s-2 only.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ttm.engine.fees import load_fees
from ttm.research.contracts import BuildSpec, Panel

DEFAULT_SPEC = BuildSpec()

TRADING_DAYS = 252
CostFn = Callable[[str, np.ndarray], np.ndarray]


def default_cost_fn(fees_path=None) -> CostFn:
    """Cost fraction per unit traded: fees from config/fees.toml plus half the spread.

    The commission minimum is ignored (the book is fractional). Lane T3 ships the real one.
    """
    f = load_fees(fees_path)
    base = f.commission_rate * (1.0 + f.vat_rate) + f.pse_fee_rate + f.sccp_fee_rate

    def cost(side: str, spread: np.ndarray) -> np.ndarray:
        if side not in ("buy", "sell"):
            raise ValueError(side)
        extra = f.sales_tax_rate if side == "sell" else 0.0
        return base + extra + 0.5 * np.asarray(spread, dtype=float)

    return cost


def zero_cost(side: str, spread: np.ndarray) -> np.ndarray:
    return np.zeros_like(np.asarray(spread, dtype=float))


@dataclass(frozen=True)
class SimResult:
    net: np.ndarray       # [T] daily net return, row s = open s-1 to open s
    gross: np.ndarray     # [T] same before costs
    bench: np.ndarray     # [T] panel.bench_ret, NaN as 0
    cost: np.ndarray      # [T] cost fraction charged in row s (trade at open s-1)
    held: np.ndarray      # [T, N] weights held over row s (post-trade at open s-1)
    turnover: float       # one-way, per year: sum (buys + sells) / 2 / years
    start: int            # first row the book is exposed; metrics use rows >= start
    n_trades: int         # rebalance events (rows where the target changed)

    @property
    def excess(self) -> np.ndarray:
        return self.net - self.bench


def _fill_spread(spread: np.ndarray) -> np.ndarray:
    """NaN spread -> that row's median spread (point in time), else 0."""
    s = np.array(spread, dtype=float)
    bad = np.isnan(s)
    if bad.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(s, axis=1)
        med = np.nan_to_num(med)
        s[bad] = np.broadcast_to(med[:, None], s.shape)[bad]
    return s


def run(panel: Panel, target: np.ndarray, spec: BuildSpec = DEFAULT_SPEC,
        cost_fn: CostFn | None = None) -> SimResult:
    target = np.nan_to_num(np.asarray(target, dtype=float))
    t_len, n = target.shape
    if (t_len, n) != panel.oret.shape:
        raise ValueError(f"target shape {target.shape} != panel {panel.oret.shape}")
    cost_fn = cost_fn or default_cost_fn()
    r = np.nan_to_num(panel.oret)            # NaN return on a held name counts as 0
    spread = _fill_spread(panel.spread)
    bench = np.nan_to_num(np.asarray(panel.bench_ret, dtype=float))

    prev = np.vstack([np.zeros((1, n)), target[:-1]])
    changed = np.flatnonzero(np.any(target != prev, axis=1))   # target rows t
    trades = changed + 1                                        # executed at open t+1
    trades = trades[trades < t_len]

    held = np.zeros((t_len, n))
    gross = np.zeros(t_len)
    cost = np.zeros(t_len)
    traded = 0.0
    q = np.zeros(n)                 # pre-trade weights at the current trade open
    bounds = np.append(trades, t_len)
    for j, u in enumerate(trades):
        v = bounds[j + 1]           # next trade open (or end)
        p = target[u - 1]           # post-trade weights at open u
        d = p - q
        buy = np.clip(d, 0, None)
        sell = np.clip(-d, 0, None)
        sp = spread[u - 1]          # spread known at the decision close
        c = float(buy @ cost_fn("buy", sp) + sell @ cost_fn("sell", sp))
        traded += float(buy.sum() + sell.sum()) / 2.0
        # Rows u+1 .. v: earn oret from open u onward, drifting, cash at 0.
        seg = r[u + 1:v + 1]
        if seg.shape[0] == 0:
            continue
        val = p * np.cumprod(1.0 + seg, axis=0)            # value per name
        tot = val.sum(axis=1) + (1.0 - p.sum())            # book value (start = 1)
        prev_tot = np.concatenate([[1.0], tot[:-1]])
        rows = np.arange(u + 1, u + 1 + seg.shape[0])
        gross[rows] = tot / prev_tot - 1.0
        held[rows[0]] = p
        held[rows[1:]] = val[:-1] / tot[:-1, None]
        cost[u + 1] = c
        q = val[-1] / tot[-1] if v < t_len else q
    net = (1.0 + gross) * (1.0 - cost) - 1.0

    start = int(trades[0]) + 1 if trades.size else t_len
    years = max(t_len - start, 1) / TRADING_DAYS
    return SimResult(net=net, gross=gross, bench=bench, cost=cost, held=held,
                     turnover=traded / years, start=min(start, t_len),
                     n_trades=int(trades.size))
