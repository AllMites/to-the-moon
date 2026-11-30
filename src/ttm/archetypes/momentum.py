"""Momentum chaser: buy recent winners, drop them when they leave the top group."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from ttm.archetypes._common import (
    current_weight,
    grid_of,
    last_close,
    portfolio_value,
    resolve_min_order,
    sized_decision,
    tiebreak,
    tradable,
)
from ttm.contracts import Bar, Decision


@dataclass(frozen=True)
class MomentumParams:
    lookback: int = 126        # formation window, trading days (~6 months)
    skip: int = 21             # most recent days excluded from formation (~1 month)
    top_frac: float = 0.2      # share of tradable names held (at least one)
    rebalance_every: int = 21  # trading days between rebalances
    max_weight: float = 0.25   # cap per name
    seed: int = 0              # tie-break only
    tolerance: float = 0.15    # rebalance a held name only if off target by > this share of target
    min_order_value: float | None = None  # PHP; None = read config/fees.toml

    @classmethod
    def grid(cls) -> list[MomentumParams]:
        return grid_of(cls, lookback=[63, 126, 252], skip=[0, 21],
                       top_frac=[0.1, 0.2, 0.33], rebalance_every=[21, 63])


class MomentumChaser:
    def __init__(self, params: MomentumParams | None = None):
        self.params = params or MomentumParams()
        self.name = "momentum"

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]:
        p = self.params
        syms = tradable(today, history)
        cur = {s: current_weight(s, cash, holdings, history) for s in syms}
        n_bars = max((len(history[s]) for s in syms), default=0)
        if n_bars == 0 or n_bars % p.rebalance_every != 0:
            return [sized_decision(s, today, cur[s], cur[s], 0.0, p.tolerance, 0.0)
                    for s in syms]

        scored: list[tuple[float, float, str]] = []
        for s in syms:
            closes = [b.close for b in history[s]]
            if len(closes) <= p.lookback + p.skip:
                continue
            end, start = closes[-1 - p.skip], closes[-1 - p.skip - p.lookback]
            if start > 0:
                scored.append((-(end / start - 1.0), tiebreak(p.seed, s), s))
        scored.sort()
        k = max(1, math.ceil(p.top_frac * len(syms)))
        chosen = {s for neg, _, s in scored[:k] if neg < 0}  # winners only
        w = min(p.max_weight, 1.0 / k)
        pv = portfolio_value(cash, holdings, history)
        mv = resolve_min_order(p.min_order_value)
        return [sized_decision(s, today, w if s in chosen else 0.0, cur[s], pv, p.tolerance, mv)
                for s in syms if last_close(history, s) is not None]
