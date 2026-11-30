"""Daily replay engine: long-only, next-open execution, point-in-time history.

Each trading day d (union of all bar days in [start, end]):
  1. pending orders execute at the open of that symbol's bar on d (sells first, then buys);
  2. delisted names are force-liquidated at the close of their last bar;
  3. equity is marked at the close (last known close for names without a bar on d);
  4. the policy sees only bars with as_of <= d (and Bar.delisted_on only once it is <= d)
     and returns Decisions, which become
     orders for the symbol's next bar. No order ever fills on the bar it was decided on.

Orders below fees.min_order_value (gross PHP) are skipped, except a full exit
(weight 0) and delisting liquidation. Shares are fractional (no PSE board lots). Decision.weight is a target fraction of
portfolio value: "buy" only raises a position, "sell" only lowers it, "hold" is ignored.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import overload

import numpy as np
import polars as pl

from ttm.contracts import Bar, Decision, Policy
from ttm.engine.fees import FeeModel

_EPS = 1e-9


class HistoryView(Sequence[Bar]):
    """Read-only prefix of one symbol's bars, ordered by (as_of, day)."""
    __slots__ = ("_bars", "_n")

    def __init__(self, bars: list[Bar], n: int) -> None:
        self._bars = bars
        self._n = n

    def __len__(self) -> int:
        return self._n

    @overload
    def __getitem__(self, i: int) -> Bar: ...
    @overload
    def __getitem__(self, i: slice) -> list[Bar]: ...

    def __getitem__(self, i):
        if isinstance(i, slice):
            return self._bars[: self._n][i]
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError("history index out of range")
        return self._bars[i]

    def __iter__(self) -> Iterator[Bar]:
        bars = self._bars
        for k in range(self._n):
            yield bars[k]


@dataclass(frozen=True)
class Trade:
    symbol: str
    day: date
    side: str  # "buy" | "sell"
    qty: float
    price: float
    fees: float
    reason: str = "policy"  # "policy" | "delisted"


@dataclass(frozen=True)
class Skipped:
    """An order the engine declined to fill, with the reason."""
    symbol: str
    day: date
    side: str
    reason: str  # "fees_exceed_proceeds" | "below_min_order_value"


@dataclass
class Result:
    days: list[date]
    equity: np.ndarray  # equity at close, one value per day
    cash: np.ndarray
    trades: list[Trade] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)
    final_value: float = 0.0

    def equity_frame(self) -> pl.DataFrame:
        return pl.DataFrame({"day": self.days, "equity": self.equity, "cash": self.cash})

    def trades_frame(self) -> pl.DataFrame:
        schema = {"symbol": pl.Utf8, "day": pl.Date, "side": pl.Utf8, "qty": pl.Float64,
                  "price": pl.Float64, "fees": pl.Float64, "reason": pl.Utf8}
        rows = [(t.symbol, t.day, t.side, t.qty, t.price, t.fees, t.reason)
                for t in self.trades]
        return pl.DataFrame(rows, schema=schema, orient="row")


def run(policy: Policy, bars_by_symbol: dict[str, list[Bar]], start: date, end: date,
        cash: float, fees: FeeModel) -> Result:
    if end < start:
        raise ValueError("end before start")
    symbols = sorted(bars_by_symbol)
    sym_idx = {s: k for k, s in enumerate(symbols)}
    n_sym = len(symbols)

    # Trading calendar and dense price matrices (NaN = no bar that day).
    days = sorted({b.day for s in symbols for b in bars_by_symbol[s] if start <= b.day <= end})
    n_days = len(days)
    day_idx = {d: i for i, d in enumerate(days)}
    open_m = np.full((n_days, n_sym), np.nan)
    close_m = np.full((n_days, n_sym), np.nan)
    liquidate_on: dict[int, list[int]] = {}
    for s in symbols:
        k = sym_idx[s]
        in_window = [b for b in bars_by_symbol[s] if b.day in day_idx]
        for b in in_window:
            i = day_idx[b.day]
            open_m[i, k] = b.open
            close_m[i, k] = b.close
        delisted = [b.delisted_on for b in bars_by_symbol[s] if b.delisted_on is not None]
        if delisted:
            cutoff = min(delisted)
            last = [b.day for b in in_window if b.day <= cutoff]
            if last:
                liquidate_on.setdefault(day_idx[max(last)], []).append(k)
    close_ff = _ffill(close_m)

    # Point-in-time visibility: per symbol, bars ordered by as_of; counts[d, s] = visible bars.
    # A delisting date is hidden (delisted_on=None) until the day it happens, even when
    # the loader stamped it on every bar of the name.
    hist_bars: list[list[Bar]] = []
    masked_bars: list[list[Bar]] = []
    delist_day: list[date | None] = []
    counts = np.zeros((n_days, n_sym), dtype=np.int64)
    day_ord = np.array([d.toordinal() for d in days], dtype=np.int64)
    for s in symbols:
        ordered = sorted(bars_by_symbol[s], key=lambda b: (b.as_of, b.day))
        hist_bars.append(ordered)
        stamps = [b.delisted_on for b in ordered if b.delisted_on is not None]
        delist_day.append(min(stamps) if stamps else None)
        masked_bars.append([replace(b, delisted_on=None) if b.delisted_on else b
                            for b in ordered] if stamps else ordered)
        asof = np.array([b.as_of.toordinal() for b in ordered], dtype=np.int64)
        counts[:, sym_idx[s]] = np.searchsorted(asof, day_ord, side="right")

    holdings = np.zeros(n_sym)
    dead = np.zeros(n_sym, dtype=bool)
    pending: dict[int, Decision] = {}
    trades: list[Trade] = []
    skipped: list[Skipped] = []
    equity = np.empty(n_days)
    cash_curve = np.empty(n_days)

    for i, today in enumerate(days):
        # 1. Execute pending orders at today's open, for symbols that trade today.
        if pending:
            opens = open_m[i]
            fillable = [k for k in pending if not np.isnan(opens[k])]
            if fillable:
                prev_close = close_ff[i - 1] if i > 0 else np.full(n_sym, np.nan)
                mark = np.where(np.isnan(opens), prev_close, opens)
                port = cash + float(np.nansum(holdings * mark))
                orders = [pending.pop(k) for k in fillable]
                for d in sorted(orders, key=lambda o: o.action != "sell"):
                    k = sym_idx[d.symbol]
                    px = float(opens[k])
                    cash, t = _fill(d, k, px, port, cash, holdings, fees, today, skipped)
                    if t is not None:
                        trades.append(t)

        # 2. Forced liquidation of delisted names at their last close.
        for k in liquidate_on.get(i, ()):
            dead[k] = True
            pending.pop(k, None)
            qty = holdings[k]
            if qty > _EPS:
                px = float(close_m[i, k])
                gross = qty * px
                fee = min(fees.total(gross, "sell"), cash + gross)  # cash never below zero
                cash += gross - fee
                holdings[k] = 0.0
                trades.append(Trade(symbols[k], today, "sell", qty, px, fee, "delisted"))

        # 3. Mark to market at the close.
        cash_curve[i] = cash
        equity[i] = cash + float(np.nansum(holdings * close_ff[i]))

        # 4. Policy decides on point-in-time history only.
        row = counts[i]
        history = {symbols[k]: HistoryView(
                       hist_bars[k] if delist_day[k] is not None and delist_day[k] <= today
                       else masked_bars[k], int(row[k]))
                   for k in range(n_sym) if row[k] > 0}
        held = {symbols[k]: float(holdings[k]) for k in np.flatnonzero(holdings > _EPS)}
        for d in policy.decide(today, history, cash, held) or ():
            if d.action == "hold":
                continue
            if d.action not in ("buy", "sell"):
                raise ValueError(f"unknown action {d.action!r}")
            if not 0.0 <= d.weight <= 1.0:
                raise ValueError(f"weight must be in [0, 1] (long-only), got {d.weight}")
            k = sym_idx.get(d.symbol)
            if k is None:
                raise KeyError(f"unknown symbol {d.symbol!r}")
            if not dead[k]:
                pending[k] = d

    final = float(equity[-1]) if n_days else float(cash)
    return Result(days=days, equity=equity, cash=cash_curve, trades=trades, skipped=skipped,
                  final_value=final)


def _fill(d: Decision, k: int, px: float, port: float, cash: float, holdings: np.ndarray,
          fees: FeeModel, today: date,
          skipped: list[Skipped]) -> tuple[float, Trade | None]:
    held_value = holdings[k] * px
    target = d.weight * port
    if d.action == "buy" and target > held_value + _EPS:
        gross = min(target - held_value, fees.max_buy_gross(cash))
        if gross <= _EPS:
            return cash, None
        if gross < fees.min_order_value:
            skipped.append(Skipped(d.symbol, today, "buy", "below_min_order_value"))
            return cash, None
        qty = gross / px
        fee = fees.total(gross, "buy")
        holdings[k] += qty
        return cash - gross - fee, Trade(d.symbol, today, "buy", qty, px, fee)
    if d.action == "sell" and target < held_value - _EPS:
        qty = holdings[k] if d.weight == 0.0 else holdings[k] - target / px
        gross = qty * px
        if gross < fees.min_order_value and d.weight != 0.0:  # full exits are exempt
            skipped.append(Skipped(d.symbol, today, "sell", "below_min_order_value"))
            return cash, None
        fee = fees.total(gross, "sell")
        if cash + gross - fee < 0.0:  # fees exceed proceeds and cash cannot cover it
            skipped.append(Skipped(d.symbol, today, "sell", "fees_exceed_proceeds"))
            return cash, None
        holdings[k] -= qty
        if d.weight == 0.0:
            holdings[k] = 0.0
        return cash + gross - fee, Trade(d.symbol, today, "sell", qty, px, fee)
    return cash, None


def _ffill(m: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs down each column."""
    if m.size == 0:
        return m.copy()
    idx = np.where(np.isnan(m), 0, np.arange(m.shape[0])[:, None])
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = m[idx, np.arange(m.shape[1])]
    return out


__all__ = ["HistoryView", "Result", "Skipped", "Trade", "run"]
