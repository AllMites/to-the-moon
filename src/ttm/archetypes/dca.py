"""Dollar-cost averager: contributes a fixed PHP amount on a schedule, never sells."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from ttm.archetypes._common import (
    ORDER_MARGIN,
    current_weight,
    grid_of,
    make_decision,
    portfolio_value,
    resolve_min_order,
    tradable,
)
from ttm.contracts import Bar, Decision


@dataclass(frozen=True)
class DCAParams:
    interval: int = 21              # trading days between contributions (~monthly)
    contribution: float = 10_000.0  # PHP per period; raised to min_order_value if below it
    max_weight: float = 0.25        # cap per name
    seed: int = 0                   # unused (kept for a uniform sweep interface)
    min_order_value: float | None = None  # PHP; None = read config/fees.toml

    @classmethod
    def grid(cls) -> list[DCAParams]:
        return grid_of(cls, interval=[5, 21, 63], contribution=[5_000.0, 10_000.0, 25_000.0])


class DollarCostAverager:
    def __init__(self, params: DCAParams | None = None):
        self.params = params or DCAParams()
        self.name = "dca"
        self._rounds = 0

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]:
        p = self.params
        syms = tradable(today, history)
        if not syms:
            return []
        n_bars = max(len(history[s]) for s in syms)
        pv = portfolio_value(cash, holdings, history)
        cur = {s: current_weight(s, cash, holdings, history) for s in syms}
        hold = [make_decision(s, today, cur[s], cur[s]) for s in syms]
        if pv <= 0 or n_bars % p.interval != 1 % p.interval:  # first bar, then every interval
            return hold
        min_value = resolve_min_order(p.min_order_value) * ORDER_MARGIN
        amount = min(max(p.contribution, min_value), cash * 0.99)  # leave room for fees
        if amount < min_value:
            return hold
        # Split across as many names as keep every order >= min_order_value; rotate which ones.
        n = max(1, min(len(syms), math.floor(amount / min_value))) if min_value > 0 else len(syms)
        start = (self._rounds * n) % len(syms)
        self._rounds += 1
        chosen = {syms[(start + j) % len(syms)] for j in range(n)}
        out = []
        for s in syms:
            if s in chosen:
                target = min(p.max_weight, cur[s] + amount / n / pv)
                if (target - cur[s]) * pv >= min_value:  # never sells; capped names are left alone
                    out.append(make_decision(s, today, target, cur[s]))
                    continue
            out.append(make_decision(s, today, cur[s], cur[s]))
        return out
