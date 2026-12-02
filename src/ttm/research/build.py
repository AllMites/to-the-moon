"""Score to target weights: a long-only, equal-weight, capped book. See docs/court.md.

Timing (contracts.py): row t of the output uses rows <= t of scores and panel only.
"""
from __future__ import annotations

import math

import numpy as np

from ttm.research.contracts import BuildSpec, Panel

DEFAULT_SPEC = BuildSpec()


def eligible(scores: np.ndarray, panel: Panel, spec: BuildSpec) -> np.ndarray:
    """bool [T, N]: listed, traded that day, liquid enough and scored, as known at row t.

    A name with no bar at row t is not bought on a stale price (review finding)."""
    with np.errstate(invalid="ignore"):
        liquid = np.nan_to_num(panel.med_value, nan=-np.inf) >= spec.min_med_value
    return panel.listed & np.isfinite(panel.close) & liquid & np.isfinite(scores)


def rebalance_rows(scores: np.ndarray, panel: Panel, spec: BuildSpec = DEFAULT_SPEC
                   ) -> np.ndarray:
    """Rows whose scores set the book: every rebalance_every rows from the first row with
    at least min_names eligible names. Scores on other rows never reach a trade."""
    n_elig = eligible(np.asarray(scores, dtype=float), panel, spec).sum(axis=1)
    ready = np.flatnonzero(n_elig >= spec.min_names)
    if ready.size == 0:
        return ready
    return np.arange(int(ready[0]), len(n_elig), spec.rebalance_every)


def weights(scores: np.ndarray, panel: Panel, spec: BuildSpec = DEFAULT_SPEC) -> np.ndarray:
    """[T, N] target weights. What the caps cut stays in cash (row sum <= 1)."""
    scores = np.asarray(scores, dtype=float)
    t_n = panel.listed.shape
    if scores.shape != t_n:
        raise ValueError(f"scores shape {scores.shape} != panel shape {t_n}")
    elig = eligible(scores, panel, spec)
    n_elig = elig.sum(axis=1)
    out = np.zeros(t_n)
    rebal = rebalance_rows(scores, panel, spec)
    if rebal.size == 0:
        return out

    held = np.zeros(t_n)  # weight set on the latest rebalance row, before delist drops
    for t in rebal:
        e = int(n_elig[t])
        if e == 0:
            continue
        k = min(max(math.ceil(spec.top_frac * e), spec.min_names), e)
        idx = np.flatnonzero(elig[t])
        # Highest score first; ties broken by column order (stable, deterministic).
        top = idx[np.argsort(-scores[t, idx], kind="stable")[:k]]
        cap = spec.max_adv_frac * panel.med_value[t, top] / spec.capital
        held[t, top] = np.minimum(np.minimum(1.0 / k, spec.max_weight), cap)

    # Carry each rebalance row forward until the next one.
    row = np.searchsorted(rebal, np.arange(t_n[0]), side="right") - 1
    live = row >= 0
    src = rebal[np.maximum(row, 0)]
    out[live] = held[src[live]]
    # A name that stops being listed goes to 0 and stays 0 until the next rebalance.
    gone = np.cumsum(~panel.listed, axis=0)
    dropped = gone[live] - gone[src[live]] > 0
    out[live] = np.where(dropped, 0.0, out[live])
    return out
