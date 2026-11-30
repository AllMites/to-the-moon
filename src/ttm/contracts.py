"""Frozen shared contracts. Lanes import these; never edit (wave 0 only)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol


@dataclass(frozen=True)
class Bar:
    """One daily bar. as_of = first date this row was knowable (point-in-time)."""
    symbol: str
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    as_of: date
    delisted_on: date | None = None


@dataclass(frozen=True)
class Decision:
    """Target position after the decision. weight in [0, 1] of portfolio value, long-only."""
    symbol: str
    day: date
    action: str  # "buy" | "sell" | "hold"
    weight: float


class Policy(Protocol):
    """Archetype or model. Sees only bars with as_of <= today (engine enforces)."""
    name: str

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]: ...
