"""Disposition-effect seller: realizes gains early, holds losers.

Stateful: remembers its own entry prices (marked at the decision-day close), so use one
instance per run. Same inputs in the same order give the same outputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ttm.archetypes._common import (
    EPS,
    current_weight,
    grid_of,
    last_close,
    make_decision,
    portfolio_value,
    resolve_min_order,
    sized_decision,
    tradable,
    valid_price,
)
from ttm.contracts import Bar, Decision


@dataclass(frozen=True)
class DispositionParams:
    gain_threshold: float = 0.10   # sell when price is this far above entry
    loss_threshold: float = 0.60   # sell a loser only after a very deep loss (capitulation)
    cooldown_days: int = 30        # calendar days before a sold name may be bought again
    max_weight: float = 0.25       # cap per name; entry weight is min(this, 1/n)
    seed: int = 0                  # unused (kept for a uniform sweep interface)
    tolerance: float = 0.15        # enter a name only if off its target by > this share of target
    min_order_value: float | None = None  # PHP; None = read config/fees.toml

    @classmethod
    def grid(cls) -> list[DispositionParams]:
        return grid_of(cls, gain_threshold=[0.05, 0.10, 0.20],
                       loss_threshold=[0.30, 0.60, 0.90],
                       cooldown_days=[0, 30, 180])


class DispositionSeller:
    def __init__(self, params: DispositionParams | None = None):
        self.params = params or DispositionParams()
        self.name = "disposition"
        self._entry: dict[str, float] = {}
        self._sold_on: dict[str, date] = {}

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]:
        p = self.params
        syms = tradable(today, history)
        if not syms:
            return []
        w_entry = min(p.max_weight, 1.0 / len(syms))
        pv = portfolio_value(cash, holdings, history)
        budget = cash / pv if pv > 0 else 0.0
        mv = resolve_min_order(p.min_order_value)
        out: list[Decision] = []
        for s in syms:
            px = last_close(history, s)
            cur = current_weight(s, cash, holdings, history)
            if not valid_price(px):  # bad quote: skip, forget any entry so it resets later
                self._entry.pop(s, None)
                continue
            if holdings.get(s, 0.0) > 0:
                entry = self._entry.setdefault(s, px)
                if not valid_price(entry):
                    self._entry[s] = px
                    entry = px
                ret = px / entry - 1.0
                if ret >= p.gain_threshold or ret <= -p.loss_threshold:
                    self._entry.pop(s, None)
                    self._sold_on[s] = today
                    out.append(make_decision(s, today, 0.0, cur))
                else:
                    out.append(make_decision(s, today, cur, cur))
                continue
            sold = self._sold_on.get(s)
            cooling = sold is not None and (today - sold).days < p.cooldown_days
            if not cooling and budget + EPS >= w_entry and w_entry * pv >= mv:
                budget -= w_entry
                self._entry[s] = px
                out.append(sized_decision(s, today, w_entry, cur, pv, p.tolerance, mv))
            else:
                out.append(make_decision(s, today, 0.0, cur))
        return out
