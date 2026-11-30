"""Block bootstrap for ratio-of-sums statistics (means, rates, shares) and AUC.

Blocks are resampled with replacement (default: decision year), so serial and cross-sectional
dependence inside a block is kept. Every statistic here is a ratio of two block sums
(mean = sum x / n, rate = sum hits / n, share = sum good-and-agreed / sum good), so one set of
block weights serves all statistics and derived differences share the same resamples.

Deterministic: the weights come from numpy default_rng(seed) and nothing else is random.
Intervals are percentile intervals. With fewer than 2 blocks no interval exists (nan).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_RESAMPLES = 2000
LEVEL = 0.95
SEED = 0
AUC_BINS = 1000


@dataclass
class Boot:
    """Point estimate, percentile interval, counts and the replicates (for derived stats)."""

    est: float
    lo: float
    hi: float
    n: int
    n_blocks: int
    reps: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    def contains_estimate(self) -> bool:
        return bool(np.isnan(self.lo) or (self.lo <= self.est <= self.hi))


def block_weights(n_blocks: int, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> np.ndarray:
    """(n_resamples, n_blocks) counts of how often each block is drawn; rows sum to n_blocks."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_resamples)


def _interval(reps: np.ndarray, level: float) -> tuple[float, float]:
    ok = reps[np.isfinite(reps)]
    if ok.size < 2:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo, hi = np.quantile(ok, [a, 1 - a])
    return float(lo), float(hi)


def _blocks(blocks) -> tuple[np.ndarray, int]:
    codes = np.unique(np.asarray(blocks), return_inverse=True)[1].ravel()
    return codes, int(codes.max()) + 1 if codes.size else 0


def block_ratio(num, den, blocks, *, n_resamples: int = N_RESAMPLES, seed: int = SEED,
                level: float = LEVEL) -> Boot:
    """Bootstrap of sum(num) / sum(den) with block resampling. A mean has den = 1 per row."""
    return block_ratios({"x": (num, den)}, blocks, n_resamples=n_resamples, seed=seed,
                        level=level)["x"]


def block_ratios(specs: dict[str, tuple], blocks, *, n_resamples: int = N_RESAMPLES,
                 seed: int = SEED, level: float = LEVEL) -> dict[str, Boot]:
    """Several ratio statistics on the same rows, bootstrapped with the SAME block draws."""
    codes, nb = _blocks(blocks)
    out: dict[str, Boot] = {}
    if nb == 0:
        nan = float("nan")
        return {k: Boot(nan, nan, nan, 0, 0) for k in specs}
    w = block_weights(nb, n_resamples, seed) if nb >= 2 else None
    for k, (num, den) in specs.items():
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        ns = np.bincount(codes, weights=num, minlength=nb)
        ds = np.bincount(codes, weights=den, minlength=nb)
        est = float(ns.sum() / ds.sum()) if ds.sum() else float("nan")
        if w is None:
            out[k] = Boot(est, float("nan"), float("nan"), len(num), nb)
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (w @ ns) / (w @ ds)
        lo, hi = _interval(reps, level)
        out[k] = Boot(est, lo, hi, len(num), nb, reps)
    return out


def diff_boot(a: Boot, b: Boot, level: float = LEVEL) -> Boot:
    """a - b with paired replicates (both must come from the same blocks and seed)."""
    reps = a.reps - b.reps if a.reps.size and a.reps.size == b.reps.size else np.empty(0)
    lo, hi = _interval(reps, level) if reps.size else (float("nan"), float("nan"))
    return Boot(a.est - b.est, lo, hi, a.n, a.n_blocks, reps)


def _auc_from_counts(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """AUC per row of (R, K) positive and negative counts per score bin (ties count half)."""
    cum_neg = np.cumsum(neg, axis=1) - neg
    num = (pos * (cum_neg + 0.5 * neg)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / (pos.sum(axis=1) * neg.sum(axis=1))


def block_auc(p, y, blocks, *, n_resamples: int = N_RESAMPLES, seed: int = SEED,
              level: float = LEVEL, bins: int = AUC_BINS) -> Boot:
    """AUC of score p for binary y with block bootstrap. p in [0, 1] is binned into `bins`
    equal-width bins (ties inside a bin count half), which makes each resample a matrix product."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y).astype(bool)
    codes, nb = _blocks(blocks)
    if nb == 0:
        nan = float("nan")
        return Boot(nan, nan, nan, 0, 0)
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    pos = np.zeros((nb, bins))
    neg = np.zeros((nb, bins))
    np.add.at(pos, (codes[y], b[y]), 1)
    np.add.at(neg, (codes[~y], b[~y]), 1)
    est = float(_auc_from_counts(pos.sum(0, keepdims=True), neg.sum(0, keepdims=True))[0])
    if nb < 2:
        return Boot(est, float("nan"), float("nan"), len(p), nb)
    w = block_weights(nb, n_resamples, seed).astype(float)
    reps = _auc_from_counts(w @ pos, w @ neg)
    lo, hi = _interval(reps, level)
    return Boot(est, lo, hi, len(p), nb, reps)


def block_ece(p, y, blocks, *, n_resamples: int = N_RESAMPLES, seed: int = SEED,
              level: float = LEVEL, bins: int = 10) -> Boot:
    """Expected calibration error (equal-width bins) with block bootstrap.

    ECE = sum over bins of n_b * |mean p_b - rate_b| / N = sum_b |sum p - sum y| / N, so each
    resample is a weighted sum of per-block, per-bin sums (same weights as block_ratios)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    codes, nb = _blocks(blocks)
    if nb == 0:
        nan = float("nan")
        return Boot(nan, nan, nan, 0, 0)
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    sp, sy, sn = (np.zeros((nb, bins)) for _ in range(3))
    np.add.at(sp, (codes, b), p)
    np.add.at(sy, (codes, b), y)
    np.add.at(sn, (codes, b), 1.0)

    def ece(w: np.ndarray) -> np.ndarray:
        return np.abs(w @ sp - w @ sy).sum(axis=1) / (w @ sn).sum(axis=1)

    est = float(ece(np.ones((1, nb)))[0])
    if nb < 2:
        return Boot(est, float("nan"), float("nan"), len(p), nb)
    reps = ece(block_weights(nb, n_resamples, seed).astype(float))
    lo, hi = _interval(reps, level)
    return Boot(est, lo, hi, len(p), nb, reps)
