"""Feature builder. No valuation features: no fundamentals are stored (docs/data-sources.md).

Leakage rules, all enforced here:
- bars and macro come from ttm.data with as_of = min(day, as_of) (the store filters by as_of);
- news rows must have published_at <= cutoff: 08:00 UTC on the decision day (after the PSE
  close, 07:30 UTC), and never later than the end of the as_of date;
- naive news timestamps are treated as UTC; tz-aware ones are converted to UTC.
News features are null when no news frame is supplied or when the window starts before
coverage (2013-04-01, docs/news-coverage.md). Zero rows inside a covered window gives
count 0 and null tone.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ttm.data import load_bars, load_macro

NEWS_START = date(2013, 4, 1)
NEWS_CUTOFF_UTC = time(8, 0)
LOOKBACK_DAYS = 420  # calendar days of bars: covers 252 trading days with slack
MACRO_DAYS = 500
CHG_DAYS = 91  # ~63 trading days

MARKET = ["mom_5", "mom_21", "mom_63", "mom_252", "vol_21", "vol_63", "dd_252", "tv_z63"]
MACRO = ["bsp_rate", "bsp_chg_63", "cpi_yoy", "php_usd_chg_63", "brent_chg_63",
         "sp500_chg_63", "vix"]
NEWS = ["news_tone_7", "news_n_7", "news_tone_30", "news_n_30", "news_tone_chg"]
FEATURES = MARKET + MACRO + NEWS


def _fin(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def _market(bars: list) -> dict[str, float | None]:
    out: dict[str, float | None] = dict.fromkeys(MARKET)
    if not bars:
        return out
    close = np.array([b.close for b in bars], float)
    vol = np.array([b.volume for b in bars], float)
    n = len(close)
    for k in (5, 21, 63, 252):
        if n > k and close[-1 - k] > 0:
            out[f"mom_{k}"] = _fin(close[-1] / close[-1 - k] - 1)
    logret = np.diff(np.log(np.where(close > 0, close, np.nan)))
    for k in (21, 63):
        if len(logret) >= k:
            out[f"vol_{k}"] = _fin(np.std(logret[-k:], ddof=1) * math.sqrt(252))
    if n >= 252:
        out["dd_252"] = _fin(close[-1] / np.max(close[-252:]) - 1)
    if n > 63:
        tv = vol * close
        prior = tv[-64:-1]
        sd = np.std(prior, ddof=1)
        if sd > 0:
            out["tv_z63"] = _fin((tv[-1] - np.mean(prior)) / sd)
    return out


def _at(points: list, ref: date) -> float | None:
    """Value of the newest point whose period <= ref (points sorted by period)."""
    val = None
    for p in points:
        if p.period > ref:
            break
        val = p.value
    return val


def _pct(points: list, day: date) -> float | None:
    if not points:
        return None
    old = _at(points, day - timedelta(days=CHG_DAYS))
    if old is None or old == 0:
        return None
    return _fin(points[-1].value / old - 1)


def _macro(m: dict, day: date) -> dict[str, float | None]:
    out: dict[str, float | None] = dict.fromkeys(MACRO)
    bsp = m.get("BSP_RATE", [])
    if bsp:
        out["bsp_rate"] = bsp[-1].value
        old = _at(bsp, day - timedelta(days=CHG_DAYS))
        out["bsp_chg_63"] = None if old is None else bsp[-1].value - old
    cpi = m.get("PH_CPI", [])
    if cpi:
        last = cpi[-1]
        prev = last.period.replace(year=last.period.year - 1, day=min(last.period.day, 28))
        old = next((p.value for p in cpi if p.period == prev), None)
        if old:
            out["cpi_yoy"] = _fin(last.value / old - 1)
    out["php_usd_chg_63"] = _pct(m.get("PHP_USD", []), day)
    out["brent_chg_63"] = _pct(m.get("OIL_BRENT", []), day)
    out["sp500_chg_63"] = _pct(m.get("SP500", []), day)
    vix = m.get("VIX", [])
    out["vix"] = vix[-1].value if vix else None
    return out


def _utc_naive(news: pl.DataFrame) -> pl.DataFrame:
    dt = news.schema["published_at"]
    col = pl.col("published_at")
    if isinstance(dt, pl.Datetime) and dt.time_zone is not None:
        col = col.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    return news.with_columns(col.cast(pl.Datetime("us")).alias("published_at"))


def _news(news: pl.DataFrame | None, day: date, as_of: date) -> dict[str, float | None]:
    out: dict[str, float | None] = dict.fromkeys(NEWS)
    if news is None:
        return out
    cutoff = min(datetime.combine(day, NEWS_CUTOFF_UTC),
                 datetime.combine(as_of + timedelta(days=1), time(0)) - timedelta(microseconds=1))
    df = _utc_naive(news).filter(pl.col("published_at") <= cutoff)
    means: dict[int, float | None] = {}
    for w in (7, 30):
        if day - timedelta(days=w) < NEWS_START:
            continue
        sub = df.filter(pl.col("published_at") > cutoff - timedelta(days=w))
        out[f"news_n_{w}"] = float(sub.height)
        means[w] = _fin(sub["tone"].mean()) if sub.height else None
        out[f"news_tone_{w}"] = means[w]
    if means.get(7) is not None and means.get(30) is not None:
        out["news_tone_chg"] = means[7] - means[30]
    return out


def build_features(symbol: str, day: date, as_of: date | None = None, *,
                   root: Path | str | None = None,
                   news: pl.DataFrame | None = None) -> dict[str, float | None]:
    """Features for `symbol` on decision day `day`, using only info known by min(day, as_of).

    `news` is a frame shaped like ttm.news.SCHEMA (published_at, tone); None means no news
    available, so the news features are null (never zero).
    """
    q = day if as_of is None else min(as_of, day)
    bars = load_bars([symbol], day - timedelta(days=LOOKBACK_DAYS), day, q, root).get(symbol, [])
    macro = load_macro(["BSP_RATE", "PH_CPI", "PHP_USD", "OIL_BRENT", "SP500", "VIX"], q,
                       day - timedelta(days=MACRO_DAYS), root)
    return {**_market(bars), **_macro(macro, day), **_news(news, day, q)}


def feature_table(symbols: list[str], days: list[date], as_of: date | None = None, *,
                  root: Path | str | None = None,
                  news: pl.DataFrame | None = None) -> pl.DataFrame:
    """One row per (symbol, day): columns symbol, day, then FEATURES. Deterministic order."""
    rows = [{"symbol": s, "day": d, **build_features(s, d, as_of, root=root, news=news)}
            for s in sorted(symbols) for d in sorted(days)]
    schema = {"symbol": pl.Utf8, "day": pl.Date, **dict.fromkeys(FEATURES, pl.Float64)}
    return pl.DataFrame(rows, schema=schema)
