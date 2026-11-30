"""Small synthetic dataset so tests and lanes run with no network.

Everything here is fabricated on purpose and tagged source="fixture". Never mix it
with real data in one root. Shape mirrors the real store:
- PSEI (index), AAA and BBB (survivors), CCC (IPO mid-sample),
  DDD (fails, delisted 2015-03-31), EEE (bought out at a premium, delisted 2018-09-28).
- One corrected bar: AAA on 2014-05-05, fixed by a row published 2014-05-12.
- Macro: PH_CPI monthly (public 10 days after month end, one revised vintage),
  BSP_RATE, PHP_USD, OIL_BRENT, SP500, VIX daily.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ttm.data import store

START = date(2010, 1, 4)
END = date(2020, 12, 31)
CORRECTED_DAY = date(2014, 5, 5)
CORRECTION_AS_OF = date(2014, 5, 12)
CPI_REVISED_PERIOD = date(2016, 6, 1)

# symbol: (listed_on, delisted_on, annual drift, annual vol, start price)
SPECS: dict[str, tuple[date, date | None, float, float, float]] = {
    "PSEI": (date(1990, 1, 1), None, 0.06, 0.18, 3000.0),
    "AAA": (date(1995, 3, 1), None, 0.08, 0.25, 50.0),
    "BBB": (date(2001, 7, 2), None, 0.03, 0.30, 12.0),
    "CCC": (date(2012, 6, 1), None, 0.05, 0.35, 8.0),
    "DDD": (date(2005, 2, 1), date(2015, 3, 31), -0.60, 0.45, 20.0),
    "EEE": (date(2003, 9, 1), date(2018, 9, 28), 0.10, 0.30, 30.0),
}
DELISTED = {s: v[1] for s, v in SPECS.items() if v[1] is not None}


def trading_days(start: date = START, end: date = END) -> list[date]:
    days, d = [], start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _bars(rng: np.random.Generator) -> pl.DataFrame:
    days = trading_days()
    rows = []
    for sym, (listed, delisted, mu, vol, p0) in SPECS.items():
        live = [d for d in days if d >= listed and (delisted is None or d < delisted)]
        dt = 1 / 252
        rets = rng.normal((mu - vol * vol / 2) * dt, vol * np.sqrt(dt), len(live))
        closes = p0 * np.exp(np.cumsum(rets))
        if sym == "EEE":  # tender offer: last two months pinned at a 30% premium
            closes[-40:] = closes[-41] * 1.30
        prev = p0
        for d, c in zip(live, closes):
            o = prev
            hi, lo = max(o, c) * 1.01, min(o, c) * 0.99
            vol_sh = float(rng.integers(10_000, 1_000_000))
            rows.append((sym, d, o, hi, lo, float(c), vol_sh, vol_sh * float(c), d, "fixture"))
            prev = c
    df = pl.DataFrame(rows, schema=list(store.BAR_SCHEMA), orient="row")
    # original AAA bar on CORRECTED_DAY had a fat-finger close; correction published later
    orig = df.filter((pl.col("symbol") == "AAA") & (pl.col("day") == CORRECTED_DAY))
    bad = orig.with_columns(pl.col("close") * 10)
    good = orig.with_columns(pl.lit(CORRECTION_AS_OF).alias("as_of"))
    rest = df.filter(~((pl.col("symbol") == "AAA") & (pl.col("day") == CORRECTED_DAY)))
    return pl.concat([rest, bad, good])


def _listings() -> pl.DataFrame:
    rows = [(s, f"Fixture {s}", v[0], v[1], "fixture") for s, v in SPECS.items()]
    return pl.DataFrame(rows, schema=list(store.LISTING_SCHEMA), orient="row")


def _month_starts(start: date, end: date) -> list[date]:
    out, y, m = [], start.year, start.month
    while date(y, m, 1) <= end:
        out.append(date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _month_end(d: date) -> date:
    nxt = date(d.year + 1, 1, 1) if d.month == 12 else date(d.year, d.month + 1, 1)
    return nxt - timedelta(days=1)


def _macro(rng: np.random.Generator) -> pl.DataFrame:
    rows = []
    cpi = 100.0
    for p in _month_starts(START, END):
        cpi *= 1 + rng.normal(0.003, 0.002)
        rows.append(("PH_CPI", p, cpi, _month_end(p) + timedelta(days=10), "fixture"))
        if p == CPI_REVISED_PERIOD:  # revised vintage one month later
            rows.append(("PH_CPI", p, cpi * 1.01, _month_end(p) + timedelta(days=40), "fixture"))
    rate, fx, oil, spx, vix = 4.0, 45.0, 80.0, 1100.0, 20.0
    for d in trading_days():
        if d.day == 1 or (d.weekday() == 0 and d.day <= 3):
            rate = max(2.0, rate + float(rng.choice([-0.25, 0.0, 0.0, 0.25])))
        fx *= np.exp(rng.normal(0, 0.004))
        oil *= np.exp(rng.normal(0, 0.02))
        spx *= np.exp(rng.normal(0.0003, 0.011))
        vix = max(9.0, vix + rng.normal(0, 1.0) - 0.05 * (vix - 20))
        rows += [
            ("BSP_RATE", d, rate, d, "fixture"),
            ("PHP_USD", d, fx, d + timedelta(days=1), "fixture"),
            ("OIL_BRENT", d, oil, d + timedelta(days=1), "fixture"),
            ("SP500", d, spx, d + timedelta(days=1), "fixture"),
            ("VIX", d, vix, d + timedelta(days=1), "fixture"),
        ]
    return pl.DataFrame(rows, schema=list(store.MACRO_SCHEMA), orient="row")


def build(root: Path | str, seed: int = 7) -> Path:
    """Write the synthetic dataset into `root` and return it."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    store.save_listings(_listings(), root)
    store.save_bars(_bars(rng), root)
    store.save_macro(_macro(rng), root)
    return root
