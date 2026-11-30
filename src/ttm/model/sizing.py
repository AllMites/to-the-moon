"""Position sizing as code (decision 6): probability and recent vol -> target weight in [0, 1].

- Fractional Kelly: for a bet that wins `payoff` per unit risked with probability p,
  f* = p - (1 - p) / payoff; weight = clip(fraction * f*, 0, cap).
- Vol target: conviction = clip(2p - 1, 0, 1) scaled by target_vol / vol, capped. Missing or
  non-positive vol uses scale 1.
Both are non-decreasing in p. Long-only, so a negative edge is weight 0.
Action against the current weight: buy if target > current + threshold, sell if target <
current - threshold, else hold.
"""
from __future__ import annotations

import math

KELLY_FRACTION = 0.25
TARGET_VOL = 0.20
CAP = 1.0
THRESHOLD = 0.05


def kelly_weight(p: float, payoff: float = 1.0, fraction: float = KELLY_FRACTION,
                 cap: float = CAP) -> float:
    if not 0.0 <= p <= 1.0 or payoff <= 0 or fraction < 0:
        raise ValueError("need p in [0,1], payoff > 0, fraction >= 0")
    return min(max(fraction * (p - (1.0 - p) / payoff), 0.0), min(cap, 1.0))


def vol_target_weight(p: float, vol: float | None, target_vol: float = TARGET_VOL,
                      cap: float = CAP) -> float:
    if not 0.0 <= p <= 1.0 or target_vol <= 0:
        raise ValueError("need p in [0,1], target_vol > 0")
    scale = target_vol / vol if vol is not None and math.isfinite(vol) and vol > 0 else 1.0
    return min(max(min(max(2.0 * p - 1.0, 0.0), 1.0) * scale, 0.0), min(cap, 1.0))


def target_weight(p: float, vol: float | None, method: str = "kelly") -> float:
    if method == "kelly":
        return kelly_weight(p)
    if method == "vol":
        return vol_target_weight(p, vol)
    raise ValueError(f"unknown sizing method {method!r}")


def action(target: float, current: float, threshold: float = THRESHOLD) -> str:
    if target > current + threshold:
        return "buy"
    if target < current - threshold:
        return "sell"
    return "hold"
