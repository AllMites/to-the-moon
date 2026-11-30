"""News-reactor: buys on good news, sells on bad news, using an injected signal.

`news_signal(symbol, today)` returns a float in [-1, 1] built only from news published on or
before `today`. Point-in-time correctness is the caller's job (news lane / feature lane).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from ttm.archetypes._common import (
    current_weight,
    grid_of,
    portfolio_value,
    resolve_min_order,
    sized_decision,
    tradable,
)
from ttm.contracts import Bar, Decision

NewsSignal = Callable[[str, date], float]


@dataclass(frozen=True)
class NewsParams:
    buy_threshold: float = 0.3     # signal >= this: hold at max_weight
    sell_threshold: float = -0.3   # signal <= this: exit
    max_weight: float = 0.25       # cap per name
    seed: int = 0                  # unused (kept for a uniform sweep interface)
    tolerance: float = 0.15        # top up only if off target by > this share of target
    min_order_value: float | None = None  # PHP; None = read config/fees.toml

    @classmethod
    def grid(cls) -> list[NewsParams]:
        return grid_of(cls, buy_threshold=[0.1, 0.3, 0.5],
                       sell_threshold=[-0.1, -0.3, -0.5])


class NewsReactor:
    def __init__(self, news_signal: NewsSignal, params: NewsParams | None = None):
        self.params = params or NewsParams()
        self.news_signal = news_signal
        self.name = "news"

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]:
        p = self.params
        out = []
        budget = 1.0
        pv = portfolio_value(cash, holdings, history)
        mv = resolve_min_order(p.min_order_value)
        for s in tradable(today, history):
            cur = current_weight(s, cash, holdings, history)
            sig = self.news_signal(s, today)
            if sig is None or math.isnan(sig):
                sig = 0.0
            if sig >= p.buy_threshold:
                target = max(cur, p.max_weight)
            elif sig <= p.sell_threshold:
                target = 0.0
            else:
                target = cur
            target = min(target, budget)
            budget -= target
            out.append(sized_decision(s, today, target, cur, pv, p.tolerance, mv))
        return out
