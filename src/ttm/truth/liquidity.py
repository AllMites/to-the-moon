"""Tick, board lot and bid-ask spread estimates on wide [T, N] arrays (NaN = no bar).

Timing rule: row t uses rows <= t only.
"""
from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np

LOTS_PATH = Path(__file__).resolve().parents[3] / "config" / "pse_lots.toml"
SPREAD_CAP = 0.10
MIN_OBS = 5   # two-day estimates needed in the window, else fall back to the floor


@lru_cache(maxsize=4)
def _bands(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as fh:
        rows = tomllib.load(fh)["band"]
    rows = sorted(rows, key=lambda r: r["min_price"])
    return (np.array([r["min_price"] for r in rows], dtype=float),
            np.array([r["tick"] for r in rows], dtype=float),
            np.array([r["lot"] for r in rows], dtype=float))


def _lookup(close: np.ndarray, col: int, path: str | Path | None) -> np.ndarray:
    edges = _bands(str(path or LOTS_PATH))
    c = np.asarray(close, dtype=float)
    idx = np.clip(np.searchsorted(edges[0], np.where(np.isnan(c), 0.0, c),
                                  side="right") - 1, 0, len(edges[0]) - 1)
    return np.where(np.isnan(c), np.nan, edges[col][idx])


def tick(close: np.ndarray, path: str | Path | None = None) -> np.ndarray:
    """Minimum price increment at `close`; NaN where close is NaN."""
    return _lookup(close, 1, path)


def board_lot(close: np.ndarray, path: str | Path | None = None) -> np.ndarray:
    """Shares per board lot at `close`; NaN where close is NaN."""
    return _lookup(close, 2, path)


def spread_estimate(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                    window: int = 21) -> np.ndarray:
    """Full bid-ask spread as a fraction of price (Abdi and Ranaldo 2017, close-high-low).

    Two-day estimate at row t: s2 = 4 (c[t-1] - eta[t-1]) (c[t-1] - eta[t]) with log prices
    and eta = mid of log high and log low. Negatives set to zero, averaged over the trailing
    `window` rows of each name (NaN pairs skipped), then sqrt. Floored at tick / close,
    capped at SPREAD_CAP; fewer than MIN_OBS pairs gives the floor.
    """
    h, lo, c = (np.asarray(a, dtype=float) for a in (high, low, close))
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (h > 0) & (lo > 0) & (c > 0)
        lc = np.where(ok, np.log(np.where(ok, c, 1.0)), np.nan)
        eta = np.where(ok, (np.log(np.where(ok, h, 1.0)) + np.log(np.where(ok, lo, 1.0))) / 2,
                       np.nan)
        s2 = np.full(c.shape, np.nan)
        s2[1:] = 4.0 * (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:])
        s2 = np.maximum(s2, 0.0)           # NaN stays NaN
        valid = ~np.isnan(s2)
        zero = np.zeros((1, c.shape[1]))
        cs = np.vstack([zero, np.cumsum(np.where(valid, s2, 0.0), axis=0)])
        cn = np.vstack([zero, np.cumsum(valid, axis=0)])
        t = np.arange(c.shape[0])
        lo_i = np.maximum(t + 1 - window, 0)
        tot = cs[t + 1] - cs[lo_i]
        cnt = cn[t + 1] - cn[lo_i]
        est = np.where(cnt >= MIN_OBS, np.sqrt(tot / np.maximum(cnt, 1)), 0.0)
        floor = np.nan_to_num(tick(c) / c, nan=0.0)
        out = np.minimum(np.maximum(est, floor), SPREAD_CAP)
    return np.where(np.isnan(c), np.nan, out)
