"""Dollar-cost averager: invests a fixed share of cash on a schedule, never sells."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ttm.archetypes._common import (
    current_weight,
    grid_of,
    make_decision,
    portfolio_value,
    tradable,
)
from ttm.contracts import Bar, Decision


@dataclass(frozen=True)
class DCAParams:
    interval: int = 21          # trading days between contributions
    cash_frac: float = 0.05     # share of current cash deployed each time
    max_weight: float = 0.25    # cap per name
    seed: int = 0               # unused (kept for a uniform sweep interface)

    @classmethod
    def grid(cls) -> list[DCAParams]:
        return grid_of(cls, interval=[5, 21, 63], cash_frac=[0.02, 0.05, 0.10])


class DollarCostAverager:
    def __init__(self, params: DCAParams | None = None):
        self.params = params or DCAParams()
        self.name = "dca"

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]:
        p = self.params
        syms = tradable(today, history)
        if not syms:
            return []
        n_bars = max(len(history[s]) for s in syms)
        pv = portfolio_value(cash, holdings, history)
        cur = {s: current_weight(s, cash, holdings, history) for s in syms}
        add = 0.0
        if pv > 0 and n_bars % p.interval == 1 % p.interval:  # first bar, then every interval
            add = p.cash_frac * cash / pv / len(syms)
        # Never sells: a name that drifted above the cap is simply left alone.
        return [make_decision(s, today, max(cur[s], min(p.max_weight, cur[s] + add)), cur[s])
                for s in syms]
