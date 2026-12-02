"""Synthetic panels and toy signals for the court tests. No network, no real data."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from ttm.research.contracts import Panel


def business_days(start: date, n: int) -> tuple[date, ...]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return tuple(out)


def make_panel(t: int = 1500, n: int = 60, *, seed: int = 0, edge: float = 0.0,
               vol: float = 0.02, spread: float = 0.01, start: date = date(2012, 1, 2),
               half_life: float = 60.0) -> Panel:
    """Noise panel, optionally with a planted edge.

    oret is iid normal(0, vol). With edge > 0, a persistent feature z (AR(1), unit variance,
    given half-life) is stored in extra["z"]; row s return gets + edge * z[s-1], so z known
    at close s-1 predicts tomorrow's open-to-open return. ret = oret and bench = the
    equal-weight mean, so a random book has zero expected excess before costs.
    """
    rng = np.random.default_rng(seed)
    oret = rng.normal(0.0, vol, (t, n))
    z = np.zeros((t, n))
    phi = 0.5 ** (1.0 / half_life)
    z[0] = rng.normal(size=n)
    shocks = rng.normal(size=(t, n)) * np.sqrt(1 - phi * phi)
    for i in range(1, t):
        z[i] = phi * z[i - 1] + shocks[i]
    if edge:
        oret[1:] += edge * z[:-1]
    oret[0] = np.nan
    open_ = 100.0 * np.cumprod(1.0 + np.nan_to_num(oret), axis=0)
    # Median traded value: fixed per name, log-spread from ~0.5M to ~40M PHP.
    med = np.exp(rng.uniform(np.log(5e5), np.log(4e7), n))[None, :].repeat(t, axis=0)
    listed = np.ones((t, n), dtype=bool)
    bench = np.full(t, np.nan)
    bench[1:] = oret[1:].mean(axis=1)
    return Panel(days=business_days(start, t), symbols=tuple(f"S{i:03d}" for i in range(n)),
                 open=open_, close=open_.copy(), value=med.copy(), ret=oret.copy(),
                 oret=oret, med_value=med, spread=np.full((t, n), spread),
                 board_lot=np.ones((t, n)), listed=listed, bench_ret=bench,
                 extra={"z": z})


@dataclass
class NoiseSignal:
    """Random scores; row t depends on the seed only."""
    seed: int
    family: str = "noise"
    name: str = field(init=False)

    def __post_init__(self):
        self.name = f"noise_{self.seed}"

    def params(self) -> dict:
        return {"seed": self.seed}

    def scores(self, panel: Panel) -> np.ndarray:
        t, n = panel.listed.shape
        # Generator draws are sequential, so a shorter panel gets the same prefix.
        return np.random.default_rng(self.seed).normal(size=(t, n))


@dataclass
class EdgeSignal:
    """Reads the planted feature z at row t (legal: known at close t)."""
    family: str = "planted"
    name: str = "edge_z"

    def params(self) -> dict:
        return {}

    def scores(self, panel: Panel) -> np.ndarray:
        return np.array(panel.extra["z"], dtype=float)


@dataclass
class PeekSignal:
    """Cheats: scores row t with oret[t + ahead]. ahead=1 is the open-to-open return that
    ends at tomorrow's open (useless to the book, still a leak); ahead=2 is the return the
    book traded at tomorrow's open actually earns."""
    ahead: int = 2
    family: str = "cheat"
    name: str = "peek"

    def params(self) -> dict:
        return {"ahead": self.ahead}

    def scores(self, panel: Panel) -> np.ndarray:
        s = np.full(panel.oret.shape, np.nan)
        s[:-self.ahead] = panel.oret[self.ahead:]
        return s


@dataclass
class MomentumSignal:
    """Trailing open-to-open momentum; legal."""
    lookback: int = 60
    family: str = "momentum"
    name: str = "mom_60"

    def params(self) -> dict:
        return {"lookback": self.lookback}

    def scores(self, panel: Panel) -> np.ndarray:
        g = np.cumsum(np.log1p(np.nan_to_num(panel.oret)), axis=0)
        s = np.full(g.shape, np.nan)
        s[self.lookback:] = g[self.lookback:] - g[:-self.lookback]
        return s
