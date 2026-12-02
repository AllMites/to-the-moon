"""Calendar signal families. Row t uses only days[t] and rows <= t.

The next trading day is not known in advance (holidays), so every rule uses the next
calendar WEEKDAY after days[t] as its stand-in. Weekday arithmetic reads no future rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import ClassVar

import numpy as np

from ttm.research.contracts import Panel
from ttm.research.signals.price import _Signal

_MIN_YEARS = 2        # same_month needs at least this many past years with a month return
_MIN_COVER = 0.8      # a month counts for a name if it has returns on this share of its days


def _next_weekday(d: date) -> date:
    return d + timedelta(days=(3 if d.weekday() == 4 else 2 if d.weekday() == 5 else 1))


def _next_weekdays(days: tuple[date, ...]) -> list[date]:
    return [_next_weekday(d) for d in days]


def _weekday_no_in_month(d: date) -> int:
    """1-based count of weekdays from the 1st of d's month up to d inclusive."""
    first = d.replace(day=1)
    return sum(1 for i in range(d.day) if (first + timedelta(days=i)).weekday() < 5)


def _is_last_weekday(d: date) -> bool:
    return _next_weekday(d).month != d.month


def _equal_where(panel: Panel, on: np.ndarray) -> np.ndarray:
    """Score 1.0 for every listed name on rows where `on` is True, else NaN."""
    out = np.where(panel.listed & on[:, None], 1.0, np.nan)
    return out


@dataclass(frozen=True)
class SameMonth(_Signal):
    """Seasonality: a name's mean return in the calendar month of the next weekday, past k years.

    Mechanism: recurring flows (bonuses, dividends, tax and fund windows) repeat each year.
    Month return = compounded daily returns, kept if the name has returns on 80% of the
    month's days; needs at least 2 past years. Only earlier years' months are read.
    Source: Heston and Sadka 2008 (recalled, unverified).
    Fails when: 3 to 5 samples per name is mostly noise, and the winners change each year.
    """
    family: ClassVar[str] = "same_month"
    years: int = 5

    @property
    def name(self) -> str:
        return f"samemonth_{self.years}"

    def _compute(self, panel: Panel) -> np.ndarray:
        T, N = panel.ret.shape
        if T == 0:
            return np.full((T, N), np.nan)
        key = np.array([d.year * 12 + d.month - 1 for d in panel.days])
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        gkey = key[starts]
        ok = np.isfinite(panel.ret)
        lr = np.where(ok, np.log1p(np.maximum(np.where(ok, panel.ret, 0.0), -0.999999)), 0.0)
        gsum = np.add.reduceat(lr, starts, axis=0)
        gcnt = np.add.reduceat(ok.astype(float), starts, axis=0)
        glen = np.diff(np.r_[starts, T])[:, None]
        gret = np.where(gcnt >= _MIN_COVER * glen, np.expm1(gsum), np.nan)

        nxt = _next_weekdays(panel.days)
        ny = np.array([d.year for d in nxt])
        nm = np.array([d.month - 1 for d in nxt])
        tot, cnt = np.zeros((T, N)), np.zeros((T, N))
        for j in range(1, self.years + 1):
            want = (ny - j) * 12 + nm
            pos = np.minimum(np.searchsorted(gkey, want), len(gkey) - 1)
            hit = gkey[pos] == want
            m = np.where(hit[:, None], gret[pos], np.nan)
            good = np.isfinite(m)
            tot += np.where(good, m, 0.0)
            cnt += good
        return np.where(cnt >= _MIN_YEARS, tot / np.maximum(cnt, 1), np.nan)


@dataclass(frozen=True)
class TurnOfMonth(_Signal):
    """Turn-of-month timing: hold only around month end, cash otherwise (equal score, all names).

    Rule: scored when the next weekday is the last weekday of its month or one of the first
    3 weekdays of a month; NaN (cash) otherwise. Holidays are ignored (weekday approximation).
    Mechanism: salary, pension and fund inflows land at month turn and lift prices.
    Source: Ariel 1987; Lakonishok and Smidt 1988 (recalled, unverified).
    Fails when: about 4 days in, 4 days out roundtrips monthly, so 1.2% costs x 12 swamp the edge.
    """
    family: ClassVar[str] = "turn_of_month"

    @property
    def name(self) -> str:
        return "turn_of_month"

    def _compute(self, panel: Panel) -> np.ndarray:
        nxt = _next_weekdays(panel.days)
        on = np.array([_is_last_weekday(d) or _weekday_no_in_month(d) <= 3 for d in nxt],
                      dtype=bool)
        return _equal_where(panel, on)


@dataclass(frozen=True)
class SellInMay(_Signal):
    """Sell in May: hold November through April, cash May through October (equal score).

    Rule: scored when the month of the next weekday is Nov, Dec, Jan, Feb, Mar or Apr.
    Mechanism: weaker summer returns (holidays, lower risk appetite), the Halloween effect.
    Source: Bouman and Jacobsen 2002 (recalled, unverified).
    Fails when: a few huge bull years dominate, and half the time in cash trails the index.
    """
    family: ClassVar[str] = "sell_in_may"

    @property
    def name(self) -> str:
        return "sell_in_may"

    def _compute(self, panel: Panel) -> np.ndarray:
        on = np.array([d.month in (11, 12, 1, 2, 3, 4) for d in _next_weekdays(panel.days)],
                      dtype=bool)
        return _equal_where(panel, on)


def grid() -> list:
    """Every calendar variant to be searched (4)."""
    return [SameMonth(3), SameMonth(5), TurnOfMonth(), SellInMay()]
