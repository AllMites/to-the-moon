"""Shared helpers for archetypes. Pure functions over the history the engine passes in."""
from __future__ import annotations

import functools
import itertools
import math
import random
from datetime import date
from typing import Any

from ttm.contracts import Bar, Decision
from ttm.engine.fees import load_fees

EPS = 1e-9
ORDER_MARGIN = 1.1  # orders fill at the next open; keep sized orders clear of the minimum


def grid_of(cls: type, **axes: list[Any]) -> list[Any]:
    """Cartesian product of parameter axes as a list of `cls` instances (axis order kept)."""
    keys = list(axes)
    return [cls(**dict(zip(keys, vals, strict=True)))
            for vals in itertools.product(*(axes[k] for k in keys))]


def tradable(today: date, history: dict[str, list[Bar]]) -> list[str]:
    """Sorted symbols with at least one bar and not delisted as of today."""
    out = []
    for sym in sorted(history):
        bars = history[sym]
        if not bars:
            continue
        d = bars[-1].delisted_on
        if d is not None and d <= today:
            continue
        out.append(sym)
    return out


def last_close(history: dict[str, list[Bar]], sym: str) -> float | None:
    bars = history.get(sym)
    return bars[-1].close if bars else None


def portfolio_value(cash: float, holdings: dict[str, float],
                    history: dict[str, list[Bar]]) -> float:
    """Cash plus holdings (shares) marked at last close. Unpriced holdings count as zero."""
    total = cash
    for sym, qty in holdings.items():
        px = last_close(history, sym)
        if px is not None and qty > 0:
            total += qty * px
    return total


def current_weight(sym: str, cash: float, holdings: dict[str, float],
                   history: dict[str, list[Bar]]) -> float:
    pv = portfolio_value(cash, holdings, history)
    px = last_close(history, sym)
    if pv <= 0 or px is None:
        return 0.0
    return min(1.0, max(0.0, holdings.get(sym, 0.0) * px / pv))


def make_decision(sym: str, today: date, target: float, current: float) -> Decision:
    target = min(1.0, max(0.0, target))
    if target > current + EPS:
        action = "buy"
    elif target < current - EPS:
        action = "sell"
    else:
        action = "hold"
    return Decision(sym, today, action, target)


def tiebreak(seed: int, sym: str) -> float:
    """Deterministic per-(seed, symbol) number in [0, 1) for breaking ranking ties."""
    return random.Random(f"{seed}:{sym}").random()


@functools.cache
def _config_min_order_value() -> float:
    return load_fees().min_order_value


def resolve_min_order(override: float | None = None) -> float:
    """Minimum order value in PHP: `override` if given, else `min_order_value` in config/fees.toml."""
    return _config_min_order_value() if override is None else float(override)


def sized_decision(sym: str, today: date, target: float, cur: float, pv: float,
                   tolerance: float, min_value: float) -> Decision:
    """Move toward `target` only if the drift is worth an order.

    Holds unless |target - cur| exceeds `tolerance` * target AND the order is at least
    `min_value` PHP. A full exit (target 0) is always allowed.
    """
    target = min(1.0, max(0.0, target))
    if target <= EPS:
        return make_decision(sym, today, 0.0, cur)
    dev = abs(target - cur)
    if dev <= tolerance * target or dev * pv < min_value * ORDER_MARGIN:
        return make_decision(sym, today, cur, cur)
    return make_decision(sym, today, target, cur)


def valid_price(px: float | None) -> bool:
    return px is not None and math.isfinite(px) and px > 0
