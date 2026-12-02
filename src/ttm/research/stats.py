"""Statistics the court uses. Formulas and citations: docs/court.md."""
from __future__ import annotations

import math
from itertools import combinations
from statistics import NormalDist

import numpy as np

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def sharpe(x, periods: int = TRADING_DAYS) -> float:
    """Annualized Sharpe of daily (excess) returns: mean / std * sqrt(periods)."""
    x = _clean(x)
    if x.size < 2:
        return 0.0
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(periods)) if sd > 0 else 0.0


def moments(x) -> tuple[float, float]:
    """Sample skewness and (non-excess) kurtosis."""
    x = _clean(x)
    if x.size < 3:
        return 0.0, 3.0
    z = x - x.mean()
    m2 = float((z**2).mean())
    if m2 <= 0:
        return 0.0, 3.0
    return float((z**3).mean() / m2**1.5), float((z**4).mean() / m2**2)


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """E[max of n_trials Sharpe estimates] under zero true Sharpe (per-period units)."""
    if n_trials <= 1 or var_sharpe <= 0:
        return 0.0
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_sharpe) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b)


def deflated_sharpe(x, n_trials: int, var_sharpe_ann: float,
                    periods: int = TRADING_DAYS) -> float:
    """P(true Sharpe > 0) after selecting the best of n_trials (Bailey, Lopez de Prado 2014).

    x: daily excess returns of this trial. var_sharpe_ann: variance of the ANNUALIZED
    Sharpes of all trials; converted to per-period units here.
    """
    x = _clean(x)
    t = x.size
    if t < 3:
        return 0.0
    sd = x.std(ddof=1)
    if sd <= 0:
        return 0.0
    sr = float(x.mean() / sd)                              # per period
    sr0 = expected_max_sharpe(n_trials, var_sharpe_ann / periods)
    g3, g4 = moments(x)
    den = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if den <= 0:
        return 0.0
    return float(_N.cdf((sr - sr0) * math.sqrt(t - 1) / math.sqrt(den)))


def pbo(m: np.ndarray, n_blocks: int = 16) -> float:
    """Probability of backtest overfitting by CSCV (Bailey, Borwein, Lopez de Prado, Zhu).

    m: [T, K] daily returns of K trials over the same days. Split rows into n_blocks;
    for every half/half split pick the best in-sample Sharpe and find its out-of-sample
    relative rank w; PBO = share of splits with logit(w) <= 0.
    """
    m = np.asarray(m, dtype=float)
    m = m[np.all(np.isfinite(m), axis=1)]
    t, k = m.shape
    if k < 2 or t < 2 * n_blocks:
        raise ValueError(f"need >= 2 trials and >= {2 * n_blocks} rows, got {m.shape}")
    edges = np.linspace(0, t, n_blocks + 1).astype(int)
    cnt = np.diff(edges).astype(float)
    s1 = np.add.reduceat(m, edges[:-1], axis=0)
    s2 = np.add.reduceat(m * m, edges[:-1], axis=0)
    combo = np.zeros((math.comb(n_blocks, n_blocks // 2), n_blocks))
    for i, c in enumerate(combinations(range(n_blocks), n_blocks // 2)):
        combo[i, list(c)] = 1.0

    def _sr(sel: np.ndarray) -> np.ndarray:
        n = (sel @ cnt)[:, None]
        mu = (sel @ s1) / n
        var = (sel @ s2) / n - mu * mu
        return mu / np.sqrt(np.maximum(var, 1e-300))

    sr_in, sr_out = _sr(combo), _sr(1.0 - combo)
    best = np.argmax(sr_in, axis=1)
    chosen = sr_out[np.arange(len(best)), best][:, None]
    rank = (sr_out <= chosen).sum(axis=1)                  # 1..K
    w = rank / (k + 1.0)
    return float(np.mean(np.log(w / (1.0 - w)) <= 0))


def stationary_bootstrap_ci(x, *, mean_block: float = 21.0, n_boot: int = 500,
                            alpha: float = 0.05, seed: int = 0,
                            periods: int = TRADING_DAYS) -> tuple[float, float]:
    """CI for the annualized mean of x (Politis and Romano 1994 stationary bootstrap)."""
    x = _clean(x)
    n = x.size
    if n < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    idx = rng.integers(0, n, n_boot)
    acc = x[idx].copy()
    new = rng.random((n - 1, n_boot)) < p
    jumps = rng.integers(0, n, (n - 1, n_boot))
    for i in range(n - 1):
        idx = np.where(new[i], jumps[i], idx + 1)
        idx[idx >= n] -= n
        acc += x[idx]
    means = acc / n * periods
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def subperiods_positive(x, n: int = 4) -> int:
    """How many of n equal consecutive sub-periods have positive summed excess."""
    x = np.nan_to_num(np.asarray(x, dtype=float))
    if x.size < n:
        return 0
    return int(sum(part.sum() > 0 for part in np.array_split(x, n)))


def max_drawdown(r) -> float:
    """Largest peak-to-trough fall of the compounded curve, as a positive fraction."""
    r = np.nan_to_num(np.asarray(r, dtype=float))
    if r.size == 0:
        return 0.0
    curve = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.maximum(curve, 1.0))
    return float(np.max(1.0 - curve / peak))


def ann_return(r, periods: int = TRADING_DAYS) -> float:
    """Compounded annual growth of daily returns r."""
    r = np.nan_to_num(np.asarray(r, dtype=float))
    if r.size == 0:
        return 0.0
    g = float(np.prod(1.0 + r))
    return g ** (periods / r.size) - 1.0 if g > 0 else -1.0


def ann_mean(r, periods: int = TRADING_DAYS) -> float:
    """Arithmetic annualized mean of daily returns."""
    x = _clean(r)
    return float(x.mean() * periods) if x.size else 0.0
