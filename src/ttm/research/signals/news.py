"""News signal family. The store (`<root>/news.parquet`, decision 25) is market-wide only.

Columns: published_at, source, tone, goldstein, themes. There is no per-symbol tone (GKG rows
are Philippines-located, not company-tagged), so the family ranks names by their sensitivity to
daily changes in market tone, signed by the recent tone trend. Cutoff rule (decision 26): news
published after 08:00 UTC on the decision day never enters row t. News is NaN before 2015-02-19
(decision 17), and a window that starts before that date is NaN.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from ttm.data import store
from ttm.features.build import NEWS_CUTOFF_UTC, NEWS_START
from ttm.research.contracts import Panel
from ttm.research.signals.macro import rolling_beta

log = logging.getLogger("ttm.research.signals")
_WARNED: set[str] = set()
_DAY = np.timedelta64(1, "D")


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> tuple[np.ndarray, np.ndarray]:
    """(published_at as naive UTC datetime64[us], tone), sorted by time, finite tone only."""
    df = pl.read_parquet(path, columns=["published_at", "tone"]).drop_nulls().sort("published_at")
    col = pl.col("published_at")
    if df.schema["published_at"].time_zone is not None:  # type: ignore[union-attr]
        col = col.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    df = df.with_columns(col.cast(pl.Datetime("us")))
    t = df["published_at"].to_numpy().astype("datetime64[us]")
    tone = df["tone"].to_numpy().astype(float)
    keep = np.isfinite(tone)
    return t[keep], tone[keep]


def _items(root: Path | str | None) -> tuple[np.ndarray, np.ndarray] | None:
    path = (store.default_root() if root is None else Path(root)) / "news.parquet"
    if not path.exists():
        if str(path) not in _WARNED:
            _WARNED.add(str(path))
            log.warning("no news store at %s: news signals are all NaN", path)
        return None
    return _load(str(path), path.stat().st_mtime)


def _window_mean(times: np.ndarray, csum: np.ndarray, lo_t: np.ndarray,
                 hi_t: np.ndarray) -> np.ndarray:
    """Mean tone of items with lo_t < published_at <= hi_t (NaN when none)."""
    lo = np.searchsorted(times, lo_t, side="right")
    hi = np.searchsorted(times, hi_t, side="right")
    n = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (csum[hi] - csum[lo]) / n, np.nan)


@dataclass(frozen=True)
class NewsTilt:
    """Claim: when market-wide Philippines news tone is improving, names that rise with tone win.
    Mechanism: beta of each name's return to daily changes in GDELT market tone (trailing window)
    times the sign of tone's change (mean over `window` days vs the `window` days before).
    Source: media tone and returns, Tetlock 2007 (recalled); GDELT tone for PSE unverified.
    Fails if: the store is a thin 3-slot-a-day sample, so tone changes are noise and the sign flips
    often, and 1.2% round trips turn that churn into a loss.
    """
    family = "news_tilt"
    window: int = 7
    beta_window: int = 252
    root: str | None = None   # data root; None = ttm.data.store.default_root()

    @property
    def name(self) -> str:
        return f"news_tilt_{self.window}_{self.beta_window}"

    def params(self) -> dict:
        return {"window": self.window, "beta_window": self.beta_window}

    def scores(self, panel: Panel) -> np.ndarray:
        out = np.full(panel.ret.shape, np.nan)
        items = _items(self.root)
        if items is None or len(panel.days) == 0:
            return out
        times, tone = items
        csum = np.concatenate([[0.0], np.cumsum(tone)])
        days = np.array(panel.days, dtype="datetime64[D]")
        cut = days.astype("datetime64[us]") + np.timedelta64(
            (NEWS_CUTOFF_UTC.hour * 60 + NEWS_CUTOFF_UTC.minute) * 60, "s")
        w = np.timedelta64(self.window, "D")
        # daily tone: items in (previous cutoff, this cutoff]; first row looks one day back
        prev = np.concatenate([[cut[0] - _DAY], cut[:-1]])
        d = _window_mean(times, csum, prev, cut)
        dchg = np.full(len(d), np.nan)
        dchg[1:] = d[1:] - d[:-1]
        recent = _window_mean(times, csum, cut - w, cut)
        before = _window_mean(times, csum, cut - 2 * w, cut - w)
        trend = np.sign(recent - before)
        trend[trend == 0] = np.nan
        first = np.datetime64(NEWS_START, "D") + 2 * w  # both windows must lie in coverage
        covered = days >= first
        dchg[days < np.datetime64(NEWS_START, "D")] = np.nan
        beta = rolling_beta(panel.ret, dchg, self.beta_window)
        score = np.where(covered[:, None] & panel.listed, beta * trend[:, None], np.nan)
        return score


def grid() -> list:
    return [NewsTilt(window=7), NewsTilt(window=30)]
