"""Feature builder. No valuation features: no fundamentals are stored (docs/data-sources.md).

Leakage rules, all enforced here:
- bars and macro come from ttm.data with as_of = min(day, as_of) (the store filters by as_of);
- news rows must have published_at <= cutoff: 08:00 UTC on the decision day (after the PSE
  close, 07:30 UTC), and never later than the end of the as_of date;
- naive news timestamps are treated as UTC; tz-aware ones are converted to UTC.
News features are null when no news frame is supplied or when the window starts before
coverage: 2015-02-19, the first full day of GDELT 2 (15-minute publish stamps), the only
source ttm.news loads. GKG 1.0 (2013-04 to 2015-02) is daily, needs a one-day lag
(docs/news-coverage.md) and is not loaded, so a 2013-2015 window would read as "no news"
(count 0) instead of unknown. Zero rows inside a covered window gives count 0 and null tone.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ttm.data import load_bars, load_macro, store

MACRO_SERIES = ["BSP_RATE", "PH_CPI", "PHP_USD", "OIL_BRENT", "SP500", "VIX"]
NEWS_START = date(2015, 2, 19)  # GDELT 2 starts 2015-02-18 23:00 UTC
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
    return _market_arrays(np.array([b.close for b in bars], float),
                          np.array([b.volume for b in bars], float))


def _market_arrays(close: np.ndarray, vol: np.ndarray) -> dict[str, float | None]:
    out: dict[str, float | None] = dict.fromkeys(MARKET)
    n = len(close)
    if not n:
        return out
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


def _seg_ids(close: np.ndarray) -> np.ndarray:
    """In-memory twin of ttm.data.store.classify's segment numbering (decision 21).

    `close` is one symbol's newest-revision closes known at a query as_of, in day order.
    A move beyond BREAK_THRESHOLD cuts the series unless the next bar reverses it (a bad
    print) or no next bar is known yet; returns 0, 1, ... per bar.
    """
    n = len(close)
    if n < 2:
        return np.zeros(n, dtype=np.int64)
    jump = np.zeros(n, dtype=bool)
    jump[1:] = np.abs(close[1:] / close[:-1] - 1) > store.BREAK_THRESHOLD
    reverts = np.zeros(n, dtype=bool)
    reverts[1:-1] = np.abs(close[2:] / close[:-2] - 1) <= store.BREAK_THRESHOLD
    spike = jump & reverts
    known = np.r_[np.ones(n - 1, dtype=bool), False]  # a next bar exists
    brk = jump & ~spike & known & ~np.r_[False, spike[:-1]]
    return np.cumsum(brk)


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
        # Match by calendar month: a period may be dated the 1st, the 15th or month end.
        ym = (last.period.year - 1, last.period.month)
        old = next((p.value for p in reversed(cpi) if (p.period.year, p.period.month) == ym),
                   None)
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


class NewsToneSignal:
    """`news_signal(symbol, today)` for the news-reactor archetype, built on `news_tone_7`.

    Value: news_tone_7 for decision day `today` (same cutoff and coverage rules as the
    feature), divided by `scale` and clipped to [-1, 1]. GDELT tone is roughly -10..+10, so
    the default scale 10 maps it onto the archetype's [-1, 1] thresholds. PH news is
    market-wide, so the symbol is ignored. None (no action) before coverage, with no news
    frame, or with no news in the window. Values are cached per day; the frame is fixed.
    """

    def __init__(self, news: pl.DataFrame | None, scale: float = 10.0):
        if scale <= 0:
            raise ValueError("scale must be > 0")
        self.news = None if news is None else _utc_naive(news)
        self.scale = scale
        self._cache: dict[date, float | None] = {}

    def __call__(self, symbol: str, today: date) -> float | None:
        if today not in self._cache:
            tone = _news(self.news, today, today)["news_tone_7"]
            self._cache[today] = None if tone is None else max(-1.0, min(1.0, tone / self.scale))
        return self._cache[today]


def build_features(symbol: str, day: date, as_of: date | None = None, *,
                   root: Path | str | None = None,
                   news: pl.DataFrame | None = None) -> dict[str, float | None]:
    """Features for `symbol` on decision day `day`, using only info known by min(day, as_of).

    `news` is a frame shaped like ttm.news.SCHEMA (published_at, tone); None means no news
    available, so the news features are null (never zero).
    """
    q = day if as_of is None else min(as_of, day)
    bars = [b for b in load_bars([symbol], day - timedelta(days=LOOKBACK_DAYS), day, q,
                                 root).get(symbol, []) if b.open > 0 and b.close > 0]
    macro = load_macro(MACRO_SERIES, q,
                       day - timedelta(days=MACRO_DAYS), root)
    return {**_market(bars), **_macro(macro, day), **_news(news, day, q)}


def feature_table(symbols: list[str], days: list[date], as_of: date | None = None, *,
                  root: Path | str | None = None,
                  news: pl.DataFrame | None = None) -> pl.DataFrame:
    """One row per (symbol, day): columns symbol, day, then FEATURES. Deterministic order.

    Same values as calling `build_features` per row, but the store is read once: bars once
    per symbol (all revisions, then the per-row as_of filter in memory), macro and news once,
    with macro and news features computed once per day.
    """
    days = sorted(days)
    r = store._root(root)
    macro_df = store._read(r, store.MACRO, store.MACRO_SCHEMA).filter(
        pl.col("series").is_in(MACRO_SERIES))
    news_n = None if news is None else _utc_naive(news)
    qs = {d: d if as_of is None else min(as_of, d) for d in days}
    per_day = {d: {**_macro(_macro_points(macro_df, d, qs[d]), d),
                   **_news(news_n, d, qs[d])} for d in days}
    # Rows with a non-positive open or close are not prices (ttm.labels.drop_invalid_bars).
    bars_df = store._read(r, store.BARS, store.BAR_SCHEMA).filter(
        pl.all_horizontal(pl.col(c) > 0 for c in ("open", "high", "low", "close")))
    rows = []
    arrays: dict[str, tuple[np.ndarray, ...]] = {}
    for s in sorted(symbols):
        base = store.base_symbol(s)
        seg_n = int(s.split(store.SEGMENT_SEP, 1)[1]) - 1 if s != base else 0
        if base not in arrays:  # load once per symbol; duplicates in `symbols` reuse it
            b = bars_df.filter(pl.col("symbol") == base).sort(["day", "as_of"])
            arrays[base] = (np.array([x.toordinal() for x in b["day"].to_list()], dtype=np.int64),
                         np.array([x.toordinal() for x in b["as_of"].to_list()], dtype=np.int64),
                         b["close"].to_numpy().astype(float),
                         b["volume"].to_numpy().astype(float))
        b_day, b_asof, b_close, b_vol = arrays[base]
        for d in days:
            lo = np.searchsorted(b_day, (d - timedelta(days=LOOKBACK_DAYS)).toordinal())
            hi = np.searchsorted(b_day, d.toordinal(), side="right")
            idx = np.arange(lo, hi)[b_asof[lo:hi] <= qs[d].toordinal()]
            # newest revision per day: rows are sorted by (day, as_of), keep each day's last
            idx = idx[np.r_[b_day[idx][1:] != b_day[idx][:-1], True]] if len(idx) else idx
            # decision 21: never look across a corporate-action break; keep only the
            # symbol's own segment (`SYM`, `SYM#2`, ...) of the bars known at q
            idx = idx[_seg_ids(b_close[idx]) == seg_n]
            rows.append({"symbol": s, "day": d,
                         **_market_arrays(b_close[idx], b_vol[idx]), **per_day[d]})
    schema = {"symbol": pl.Utf8, "day": pl.Date, **dict.fromkeys(FEATURES, pl.Float64)}
    return pl.DataFrame(rows, schema=schema).select(["symbol", "day", *FEATURES])


def _macro_points(df: pl.DataFrame, day: date, q: date) -> dict[str, list]:
    """In-memory twin of ttm.data.load_macro(MACRO_SERIES, q, day - MACRO_DAYS)."""
    df = df.filter((pl.col("as_of") <= q) & (pl.col("period") >= day - timedelta(days=MACRO_DAYS)))
    df = (df.sort(["series", "period", "as_of"])
            .unique(subset=["series", "period"], keep="last", maintain_order=True))
    out: dict[str, list] = {s: [] for s in MACRO_SERIES}
    for row in df.iter_rows(named=True):
        out[row["series"]].append(
            store.MacroPoint(row["series"], row["period"], row["value"], row["as_of"]))
    return out
