"""Price and volume signal families. All work on returns, row t uses rows <= t only.

Windows follow one rule: a score needs every return in its window to be finite (a name
with a shorter history gets NaN, "no view"), except `illiquidity` (see its docstring).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np

from ttm.research.contracts import Panel

_LOG_FLOOR = -0.999999  # keeps log1p finite for a -100% day


# ---------------------------------------------------------------- helpers

def _shift(x: np.ndarray, k: int, fill: float = np.nan) -> np.ndarray:
    """Row t of the result is row t - k of x (k >= 0); the first k rows are `fill`."""
    if k == 0:
        return x.copy()
    out = np.full_like(x, fill)
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def _wsum(a: np.ndarray, w: int) -> np.ndarray:
    """Trailing sum over rows t-w+1..t (a must be finite); NaN for t < w-1."""
    cs = np.zeros((a.shape[0] + 1,) + a.shape[1:])
    np.cumsum(a, axis=0, out=cs[1:])
    out = np.full(a.shape, np.nan)
    if a.shape[0] >= w:
        out[w - 1:] = cs[w:] - cs[:-w]
    return out


def _wmax(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing max over rows t-w+1..t (NaN treated as -inf); NaN for t < w-1."""
    m = np.where(np.isnan(x), -np.inf, x)
    cur = 1
    while cur * 2 <= w:
        m = np.maximum(m, _shift(m, cur, -np.inf))
        cur *= 2
    if cur < w:
        m = np.maximum(m, _shift(m, w - cur, -np.inf))
    m[: w - 1] = np.nan
    return m


def _logs(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """(daily log return with invalid days as 0, finite-return mask)."""
    r = panel.ret
    ok = np.isfinite(r)
    return np.where(ok, np.log1p(np.maximum(np.where(ok, r, 0.0), _LOG_FLOOR)), 0.0), ok


def _full(ok: np.ndarray, w: int) -> np.ndarray:
    """True where all w returns ending at t are finite."""
    return _wsum(ok.astype(float), w) >= w - 0.5


class _Signal:
    """Shared plumbing: params(), NaN outside `listed`. Subclasses define _compute."""
    family: ClassVar[str]

    def params(self) -> dict:
        return asdict(self)  # type: ignore[call-overload]

    def _compute(self, panel: Panel) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def scores(self, panel: Panel) -> np.ndarray:
        with np.errstate(all="ignore"):
            s = np.asarray(self._compute(panel), dtype=float)
        s = np.where(np.isfinite(s), s, np.nan)
        s[~panel.listed] = np.nan
        return s


# ---------------------------------------------------------------- families

@dataclass(frozen=True)
class Momentum(_Signal):
    """Past winners keep winning: return over `lookback` days, skipping the last `skip`.

    Mechanism: slow diffusion of information and under-reaction; the skip drops the
    short-term reversal month. Return runs from close[t-lookback] to close[t-skip].
    Source: Jegadeesh and Titman 1993 (recalled, unverified).
    Fails when: winners are the illiquid names whose paper gains cost 1.2% to trade.
    """
    family: ClassVar[str] = "momentum"
    lookback: int = 252
    skip: int = 21

    @property
    def name(self) -> str:
        return f"mom_{self.lookback}_{self.skip}"

    def _compute(self, panel: Panel) -> np.ndarray:
        lr, ok = _logs(panel)
        w = self.lookback - self.skip
        g = _shift(_wsum(lr, w), self.skip)
        full = _shift(_full(ok, w).astype(float), self.skip) > 0.5
        return np.where(full, np.expm1(g), np.nan)


@dataclass(frozen=True)
class Reversal(_Signal):
    """Recent losers bounce: negative of the return over the last `lookback` days.

    Mechanism: liquidity demand pushes price away from value and it reverts.
    Source: Jegadeesh 1990 and Lehmann 1990 (recalled, unverified).
    Fails when: the bounce is smaller than the spread, so costs eat it; turnover is high.
    """
    family: ClassVar[str] = "reversal"
    lookback: int = 5

    @property
    def name(self) -> str:
        return f"rev_{self.lookback}"

    def _compute(self, panel: Panel) -> np.ndarray:
        lr, ok = _logs(panel)
        g = _wsum(lr, self.lookback)
        return np.where(_full(ok, self.lookback), -np.expm1(g), np.nan)


@dataclass(frozen=True)
class LowVol(_Signal):
    """Calm stocks beat wild ones: negative std of daily returns over `window` days.

    Mechanism: lottery demand and leverage limits overprice high-risk names.
    Source: Ang, Hodrick, Xing and Zhang 2006 (recalled, unverified).
    Fails when: the calm names are the thin, stale-priced ones whose low vol is an artefact.
    """
    family: ClassVar[str] = "low_vol"
    window: int = 63

    @property
    def name(self) -> str:
        return f"lowvol_{self.window}"

    def _compute(self, panel: Panel) -> np.ndarray:
        r = panel.ret
        ok = np.isfinite(r)
        x = np.where(ok, r, 0.0)
        w = self.window
        s1, s2 = _wsum(x, w), _wsum(x * x, w)
        var = np.maximum((s2 - s1 * s1 / w) / (w - 1), 0.0)
        return np.where(_full(ok, w), -np.sqrt(var), np.nan)


@dataclass(frozen=True)
class LowBeta(_Signal):
    """Low-beta names earn more per unit of risk: negative rolling beta to the benchmark.

    Mechanism: leverage-constrained investors bid up high beta, flattening the market line.
    Source: Frazzini and Pedersen 2014, betting against beta (recalled, unverified).
    Fails when: low beta in a thin market is just infrequent trading, and costs eat the edge.
    """
    family: ClassVar[str] = "low_beta"
    window: int = 252

    @property
    def name(self) -> str:
        return f"lowbeta_{self.window}"

    def _compute(self, panel: Panel) -> np.ndarray:
        w = self.window
        b = np.broadcast_to(panel.bench_ret[:, None], panel.ret.shape)
        ok = np.isfinite(panel.ret) & np.isfinite(b)
        x, y = np.where(ok, panel.ret, 0.0), np.where(ok, b, 0.0)
        sx, sy, sxy, syy = _wsum(x, w), _wsum(y, w), _wsum(x * y, w), _wsum(y * y, w)
        beta = (w * sxy - sx * sy) / (w * syy - sy * sy)
        return np.where(_full(ok, w), -beta, np.nan)


@dataclass(frozen=True)
class High52w(_Signal):
    """Stocks near their 52-week high keep rising: price index over its trailing maximum.

    Mechanism: anchoring on the high makes investors slow to bid a name up through it.
    Source: George and Hwang 2004 (recalled, unverified).
    Fails when: it just re-buys momentum, and the crowded breakouts reverse within weeks.
    """
    family: ClassVar[str] = "high_52w"
    window: int = 252

    @property
    def name(self) -> str:
        return f"high52w_{self.window}"

    def _compute(self, panel: Panel) -> np.ndarray:
        lr, ok = _logs(panel)
        L = np.cumsum(lr, axis=0)
        g = L - _wmax(L, self.window)
        return np.where(_full(ok, self.window), np.exp(g), np.nan)


@dataclass(frozen=True)
class Illiquidity(_Signal):
    """Illiquid names pay a premium: Amihud measure, mean of |ret| / value over the window.

    Mechanism: investors demand extra return for stocks that move a lot per peso traded.
    Days with no traded value are skipped; needs at least half the window with value.
    Source: Amihud 2002 (recalled, unverified).
    Fails when: the premium is the spread itself; the names it picks cost the most to trade.
    """
    family: ClassVar[str] = "illiquidity"
    window: int = 63

    @property
    def name(self) -> str:
        return f"illiq_{self.window}"

    def _compute(self, panel: Panel) -> np.ndarray:
        r, v = panel.ret, panel.value
        ok = np.isfinite(r) & np.isfinite(v) & (v > 0)
        a = np.where(ok, np.abs(np.where(ok, r, 0.0)) / np.where(ok, v, 1.0) * 1e6, 0.0)
        cnt = _wsum(ok.astype(float), self.window)
        mean = _wsum(a, self.window) / np.where(cnt > 0, cnt, np.nan)
        return np.where(cnt >= self.window // 2, mean, np.nan)


@dataclass(frozen=True)
class LotteryAvoid(_Signal):
    """Avoid lottery tickets: negative of the largest one-day return in the window.

    Mechanism: gamblers overpay for names with a recent jackpot day, so those lag later.
    Source: Bali, Cakici and Whitelaw 2011, MAX effect (recalled, unverified).
    Fails when: the Philippine limit rules cap daily moves, so the max has little spread.
    """
    family: ClassVar[str] = "lottery_avoid"
    window: int = 21

    @property
    def name(self) -> str:
        return f"lottery_{self.window}"

    def _compute(self, panel: Panel) -> np.ndarray:
        ok = np.isfinite(panel.ret)
        return np.where(_full(ok, self.window), -_wmax(panel.ret, self.window), np.nan)


@dataclass(frozen=True)
class AttentionFade(_Signal):
    """Fade attention spikes: negative of 5-day mean traded value over trailing median value.

    Mechanism: retail buys what grabs attention, pushes it above value, then it fades.
    Source: Barber and Odean 2008 (recalled, unverified).
    Fails when: high volume marks real news, so the fade shorts-by-omission real winners.
    """
    family: ClassVar[str] = "attention_fade"
    window: int = 5

    @property
    def name(self) -> str:
        return f"attfade_{self.window}"

    def _compute(self, panel: Panel) -> np.ndarray:
        w = self.window
        mean = _wsum(np.nan_to_num(panel.value, nan=0.0), w) / w
        med = np.where(panel.med_value > 0, panel.med_value, np.nan)
        full = _wsum(panel.listed.astype(float), w) >= w - 0.5
        return np.where(full, -(mean / med), np.nan)


@dataclass(frozen=True)
class Trend(_Signal):
    """Uptrends persist: price index divided by its `window`-day moving average.

    Mechanism: gradual information flow and herding keep trends going for months.
    Source: Brock, Lakonishok and LeBaron 1992; Faber 2007 (recalled, unverified).
    Fails when: a choppy small market whipsaws the signal and costs are paid on each flip.
    """
    family: ClassVar[str] = "trend"
    window: int = 200

    @property
    def name(self) -> str:
        return f"trend_{self.window}"

    def _compute(self, panel: Panel) -> np.ndarray:
        lr, ok = _logs(panel)
        idx = np.exp(np.cumsum(lr, axis=0))
        return np.where(_full(ok, self.window), idx / (_wsum(idx, self.window) / self.window),
                        np.nan)


def grid() -> list:
    """Every price/volume variant to be searched (17)."""
    return (
        [Momentum(lb, sk) for lb in (63, 126, 252) for sk in (0, 21)]
        + [Reversal(k) for k in (5, 21)]
        + [LowVol(w) for w in (63, 252)]
        + [LowBeta(252)]
        + [High52w(252)]
        + [Illiquidity(w) for w in (63, 126)]
        + [LotteryAvoid(w) for w in (21, 63)]
        + [AttentionFade(5)]
        + [Trend(200)]
    )
