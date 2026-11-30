"""Position sizing as code (decisions 6 and 22): probability, base rate, vol -> target weight.

The model's p is a probability of outperforming the benchmark. Its unconditional level is the
training base rate of outperformance, which is far from 0.5 (about 0.12 on the first real
run), so sizing and actions are driven by EDGE = p - base, where base is the fold's training
base rate (mean of the training labels, computed per fold from train rows only).

- Fractional Kelly on edge: price the bet at the base rate, i.e. payoff b = (1 - base) / base
  per unit risked, so a p equal to the base rate is a fair (zero-edge) bet. Then
  f* = p - (1 - p) / b = (p - base) / (1 - base); weight = clip(fraction * f*, 0, cap).
- Vol target on edge: conviction = clip((p - base) / (1 - base), 0, 1) scaled by
  target_vol / vol, capped. Missing or non-positive vol uses scale 1.
  With base = 0.5 both reduce to the plain p-based rules (payoff 1, conviction 2p - 1).
- Action on edge (stateless): buy if edge > EDGE_THRESHOLD, sell if edge < -EDGE_THRESHOLD,
  else hold.
- Rank alternative (`ttm.model.train.rank_sizing`): per day, the top RANK_Q of p across the
  cross-section is a buy at equal weight 1/k, the bottom RANK_Q a sell at weight 0.
All weights are non-decreasing in p. Long-only, so a negative edge is weight 0.
`action` (target vs current weight) is the older stateful rule, kept for callers.
"""
from __future__ import annotations

import math

KELLY_FRACTION = 0.25
TARGET_VOL = 0.20
CAP = 1.0
THRESHOLD = 0.05
EDGE_THRESHOLD = 0.02
RANK_Q = 0.2


def kelly_weight(p: float, payoff: float = 1.0, fraction: float = KELLY_FRACTION,
                 cap: float = CAP) -> float:
    if not 0.0 <= p <= 1.0 or payoff <= 0 or fraction < 0:
        raise ValueError("need p in [0,1], payoff > 0, fraction >= 0")
    return min(max(fraction * (p - (1.0 - p) / payoff), 0.0), min(cap, 1.0))


def vol_target_weight(p: float, vol: float | None, target_vol: float = TARGET_VOL,
                      cap: float = CAP, base: float = 0.5) -> float:
    if not 0.0 <= p <= 1.0 or target_vol <= 0 or not 0.0 < base < 1.0:
        raise ValueError("need p in [0,1], target_vol > 0, base in (0,1)")
    scale = target_vol / vol if vol is not None and math.isfinite(vol) and vol > 0 else 1.0
    conviction = min(max((p - base) / (1.0 - base), 0.0), 1.0)
    return min(max(conviction * scale, 0.0), min(cap, 1.0))


def kelly_edge_weight(p: float, base: float, fraction: float = KELLY_FRACTION,
                      cap: float = CAP) -> float:
    """Kelly with the bet priced at the base rate: fraction * (p - base) / (1 - base)."""
    if not 0.0 < base < 1.0:
        raise ValueError("need base in (0,1)")
    return kelly_weight(p, payoff=(1.0 - base) / base, fraction=fraction, cap=cap)


def target_weight(p: float, vol: float | None, method: str = "kelly",
                  base: float = 0.5) -> float:
    if method == "kelly":
        return kelly_edge_weight(p, base)
    if method == "vol":
        return vol_target_weight(p, vol, base=base)
    raise ValueError(f"unknown sizing method {method!r}")


def edge_action(p: float, base: float, threshold: float = EDGE_THRESHOLD) -> str:
    e = p - base
    if e > threshold:
        return "buy"
    if e < -threshold:
        return "sell"
    return "hold"


def action(target: float, current: float, threshold: float = THRESHOLD) -> str:
    if target > current + threshold:
        return "buy"
    if target < current - threshold:
        return "sell"
    return "hold"
