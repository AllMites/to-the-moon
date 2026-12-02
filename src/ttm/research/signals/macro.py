"""Macro signal families: rank stocks by sensitivity to a macro factor, signed by its trend.

A market-wide number cannot rank stocks, so each family scores a name by its trailing beta to
the factor's daily change, multiplied by the direction the factor has recently moved.
`panel.macro[name][t]` is already the value known at the close of days[t]; row t uses rows <= t.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ttm.research.contracts import Panel

log = logging.getLogger("ttm.research.signals")

FACTORS = ("PHP_USD", "OIL_BRENT", "VIX", "SP500")


def rolling_beta(y: np.ndarray, x: np.ndarray, window: int,
                 min_obs: int | None = None) -> np.ndarray:
    """Trailing OLS slope of y[:, j] on x over rows t-window+1..t, via cumulative sums.

    y [T, N], x [T]; NaN pairs are skipped. NaN where fewer than min_obs pairs or x is flat.
    Prefix sums are sequential, so row t depends on rows <= t only.
    """
    t_n = y.shape[0]
    min_obs = max(20, window // 4) if min_obs is None else min_obs
    ok = np.isfinite(y) & np.isfinite(x)[:, None]
    yz = np.where(ok, y, 0.0)
    xz = np.where(ok, x[:, None], 0.0)
    lo = np.maximum(np.arange(t_n) + 1 - window, 0)

    def win(a: np.ndarray) -> np.ndarray:
        c = np.zeros((t_n + 1, a.shape[1]))
        np.cumsum(a, axis=0, out=c[1:])
        return c[1:] - c[lo]

    n, sx, sy = win(ok.astype(float)), win(xz), win(yz)
    sxy, sxx = win(xz * yz), win(xz * xz)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = sxx - sx * sx / n
        cov = sxy - sx * sy / n
        beta = cov / var
    good = (n >= min_obs) & (sxx > 0) & (var > 1e-9 * sxx)
    return np.where(good, beta, np.nan)


def log_chg(v: np.ndarray) -> np.ndarray:
    out = np.full(v.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[1:] = np.log(v[1:] / v[:-1])
    out[~np.isfinite(out)] = np.nan
    return out


def _diff(v: np.ndarray) -> np.ndarray:
    out = np.full(v.shape, np.nan)
    out[1:] = v[1:] - v[:-1]
    return out


def lagged(v: np.ndarray, k: int) -> np.ndarray:
    out = np.full(v.shape, np.nan)
    if k < len(v):
        out[k:] = v[:-k]
    return out


def _finish(score: np.ndarray, panel: Panel) -> np.ndarray:
    return np.where(panel.listed, score, np.nan)


def _all_nan(panel: Panel, why: str) -> np.ndarray:
    log.warning("%s: all scores NaN", why)
    return np.full(panel.ret.shape, np.nan)


@dataclass(frozen=True)
class MacroTilt:
    """Claim: names that react most to a trending factor are the ones to hold (or avoid).
    Mechanism: beta to the factor's daily log change (trailing window) times the sign of the
    factor's change over the trend window; a flat trend means no view (NaN).
    Source: factor-exposure pricing, Chen-Roll-Ross 1986 (recalled); PSE evidence unverified.
    Fails if: betas of thin, stale-priced names are mostly noise and 1.2% round trips eat the tilt.
    """
    family = "macro_tilt"
    factor: str = "PHP_USD"
    beta_window: int = 252
    trend_window: int = 63

    @property
    def name(self) -> str:
        return f"macro_tilt_{self.factor.lower()}_{self.beta_window}_{self.trend_window}"

    def params(self) -> dict:
        return {"factor": self.factor, "beta_window": self.beta_window,
                "trend_window": self.trend_window}

    def scores(self, panel: Panel) -> np.ndarray:
        f = panel.macro.get(self.factor)
        if f is None:
            return _all_nan(panel, f"{self.name}: panel has no {self.factor}")
        beta = rolling_beta(panel.ret, log_chg(f), self.beta_window)
        with np.errstate(invalid="ignore"):
            trend = np.sign(f - lagged(f, self.trend_window))
        trend[trend == 0] = np.nan
        return _finish(beta * trend[:, None], panel)


@dataclass(frozen=True)
class RateSensitivity:
    """Claim: after a BSP rate move, names with high beta to rate changes follow its direction.
    Mechanism: beta to daily changes of BSP_RATE over a long window (the rate moves rarely),
    times the sign of the latest rate move; NaN where no move fell inside the beta window.
    Source: interest-rate sensitivity of equities, Flannery-James 1984 (recalled); PSE unverified.
    Fails if: only a few dozen rate moves exist, so betas are noisy and the signal rarely flips.
    """
    family = "rate_sensitivity"
    beta_window: int = 504

    @property
    def name(self) -> str:
        return f"rate_sensitivity_{self.beta_window}"

    def params(self) -> dict:
        return {"beta_window": self.beta_window}

    def scores(self, panel: Panel) -> np.ndarray:
        f = panel.macro.get("BSP_RATE")
        if f is None:
            return _all_nan(panel, f"{self.name}: panel has no BSP_RATE")
        d = _diff(f)
        moved = np.nan_to_num(d) != 0
        # direction of the latest move: forward fill of the last non-zero change
        idx = np.maximum.accumulate(np.where(moved, np.arange(len(d)), -1))
        last = np.where(idx >= 0, np.sign(d[np.maximum(idx, 0)]), np.nan)
        c = np.concatenate([[0], np.cumsum(moved)])
        lo = np.maximum(np.arange(len(d)) + 1 - self.beta_window, 0)
        in_window = (c[1:] - c[lo]) > 0
        beta = rolling_beta(panel.ret, d, self.beta_window)
        trend = np.where(in_window, last, np.nan)
        return _finish(beta * trend[:, None], panel)


@dataclass(frozen=True)
class UsLead:
    """Claim: Manila follows New York with a lag, more so for high-beta names.
    Mechanism: beta of each name's return to the previous S&P 500 daily return (trailing window),
    times the latest S&P 500 daily return known at t.
    Source: slow cross-market information diffusion, lead-lag studies (recalled, unverified).
    Fails if: the lead is gone by the next open, so a next-open trade has already missed it.
    """
    family = "us_lead"
    beta_window: int = 252

    @property
    def name(self) -> str:
        return f"us_lead_{self.beta_window}"

    def params(self) -> dict:
        return {"beta_window": self.beta_window}

    def scores(self, panel: Panel) -> np.ndarray:
        f = panel.macro.get("SP500")
        if f is None:
            return _all_nan(panel, f"{self.name}: panel has no SP500")
        sp = log_chg(f)
        beta = rolling_beta(panel.ret, lagged(sp, 1), self.beta_window)
        return _finish(beta * sp[:, None], panel)


def grid() -> list:
    return [MacroTilt(factor=f) for f in FACTORS] + [RateSensitivity(), UsLead()]
