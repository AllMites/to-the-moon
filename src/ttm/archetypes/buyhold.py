"""Buy-and-hold: equal-weight a fixed set of names once, then never trade."""
from __future__ import annotations

import math
import random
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
class BuyHoldParams:
    n_names: int = 0     # 0 = all tradable names, else a seeded random subset of this size
    seed: int = 0        # picks the subset
    min_order_value: float | None = None  # PHP; None = read config/fees.toml

    @classmethod
    def grid(cls) -> list[BuyHoldParams]:
        return grid_of(cls, n_names=[0, 1, 5, 10], seed=[0, 1, 2])


class BuyAndHold:
    def __init__(self, params: BuyHoldParams | None = None):
        self.params = params or BuyHoldParams()
        self.name = "buyhold"
        self._picked: list[str] | None = None
        self._done = False

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]:
        p = self.params
        syms = tradable(today, history)
        if not syms:
            return []
        cur = {s: current_weight(s, cash, holdings, history) for s in syms}
        if self._done or any(q > 0 for q in holdings.values()):
            return [make_decision(s, today, cur[s], cur[s]) for s in syms]  # hold forever
        min_value = resolve_min_order(p.min_order_value) * ORDER_MARGIN
        pv = portfolio_value(cash, holdings, history)
        # Only as many names as can each get an order of at least min_order_value.
        affordable = max(1, math.floor(pv / min_value)) if min_value > 0 else len(syms)
        if self._picked is None:
            k = len(syms) if p.n_names <= 0 else min(p.n_names, len(syms))
            k = min(k, affordable)
            self._picked = sorted(random.Random(p.seed).sample(syms, k))
        picked = set(self._picked)
        w = 1.0 / len(picked)
        if pv * w < min_value:  # cannot afford a valid order yet; try again later
            return [make_decision(s, today, cur[s], cur[s]) for s in syms]
        self._done = True  # buy once
        return [make_decision(s, today, w if s in picked else cur[s], cur[s]) for s in syms]
