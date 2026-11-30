"""Buy-and-hold: equal-weight a fixed set of names once, then never trade."""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date

from ttm.archetypes._common import current_weight, grid_of, make_decision, tradable
from ttm.contracts import Bar, Decision


@dataclass(frozen=True)
class BuyHoldParams:
    n_names: int = 0     # 0 = all tradable names, else a seeded random subset of this size
    seed: int = 0        # picks the subset

    @classmethod
    def grid(cls) -> list[BuyHoldParams]:
        return grid_of(cls, n_names=[0, 1, 5, 10], seed=[0, 1, 2])


class BuyAndHold:
    def __init__(self, params: BuyHoldParams | None = None):
        self.params = params or BuyHoldParams()
        self.name = "buyhold"
        self._picked: list[str] | None = None

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]:
        p = self.params
        syms = tradable(today, history)
        if not syms:
            return []
        cur = {s: current_weight(s, cash, holdings, history) for s in syms}
        invested = any(q > 0 for q in holdings.values())
        if self._picked is None and not invested:
            k = len(syms) if p.n_names <= 0 else min(p.n_names, len(syms))
            self._picked = sorted(random.Random(p.seed).sample(syms, k))
        picked = set(self._picked or [])
        w = 1.0 / len(picked) if picked else 0.0
        return [make_decision(s, today, w if s in picked and not invested else cur[s], cur[s])
                for s in syms]
