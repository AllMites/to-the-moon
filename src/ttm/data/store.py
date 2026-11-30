"""Point-in-time store: daily bars, listings, macro series, as parquet under one root.

Tables (all under `root`, default `data/` or env TTM_DATA_DIR):
- bars.parquet: symbol, day, open, high, low, close, volume, value, as_of, source.
  A (symbol, day) may have several rows (corrections). Readers pick the newest
  row whose as_of <= the query as_of.
- listings.parquet: symbol, name, listed_on, delisted_on, source.
- macro.parquet: series, period, value, as_of, source. `period` is the date the
  observation describes; `as_of` is the first date it was public.

Leakage rules enforced here, not by callers:
- no row with as_of > query as_of is returned;
- Bar.delisted_on is only filled when the delisting itself is known by as_of.

Decision 21 (corporate-action breaks) is applied on read, so every consumer sees it:
zero/negative-price bars are dropped, and a series is cut at any daily move beyond
BREAK_THRESHOLD into `SYM`, `SYM#2`, ... (see load_bars, segments, ttm.data.quality).
No adjusted prices are made up.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from ttm.contracts import Bar

log = logging.getLogger("ttm.data")

# Decision 21: PSE daily limit is +-50%; a close-to-close move beyond this (with margin)
# is a corporate-action break (split, reverse split, reused ticker), not a return.
BREAK_THRESHOLD = 0.6
BREAK_REASON = "corporate_action_break"
SEGMENT_SEP = "#"

BARS = "bars.parquet"
LISTINGS = "listings.parquet"
MACRO = "macro.parquet"

BAR_SCHEMA = {
    "symbol": pl.Utf8, "day": pl.Date, "open": pl.Float64, "high": pl.Float64,
    "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64, "value": pl.Float64,
    "as_of": pl.Date, "source": pl.Utf8,
}
LISTING_SCHEMA = {
    "symbol": pl.Utf8, "name": pl.Utf8, "listed_on": pl.Date, "delisted_on": pl.Date,
    "source": pl.Utf8,
}
MACRO_SCHEMA = {
    "series": pl.Utf8, "period": pl.Date, "value": pl.Float64, "as_of": pl.Date,
    "source": pl.Utf8,
}


@dataclass(frozen=True)
class MacroPoint:
    """One macro observation. as_of = first date it was public (point-in-time)."""
    series: str
    period: date
    value: float
    as_of: date


def default_root() -> Path:
    return Path(os.environ.get("TTM_DATA_DIR", "data"))


def _root(root: Path | str | None) -> Path:
    return Path(root) if root is not None else default_root()


def _read(root: Path, name: str, schema: dict) -> pl.DataFrame:
    path = root / name
    if not path.exists():
        return pl.DataFrame(schema=schema)
    return pl.read_parquet(path).cast(schema)


def _write(root: Path, name: str, df: pl.DataFrame, schema: dict, key: list[str]) -> None:
    """Upsert rows by key (later writes win), sorted for stable files."""
    root.mkdir(parents=True, exist_ok=True)
    df = df.select(list(schema)).cast(schema)
    old = _read(root, name, schema)
    merged = pl.concat([old, df]).unique(subset=key, keep="last", maintain_order=True)
    merged.sort(key).write_parquet(root / name)


def save_bars(df: pl.DataFrame, root: Path | str | None = None) -> None:
    _check_bars(df)
    _write(_root(root), BARS, df, BAR_SCHEMA, ["symbol", "day", "as_of"])


def save_listings(df: pl.DataFrame, root: Path | str | None = None) -> None:
    _write(_root(root), LISTINGS, df, LISTING_SCHEMA, ["symbol"])


def save_macro(df: pl.DataFrame, root: Path | str | None = None) -> None:
    if df.filter(pl.col("as_of") < pl.col("period")).height:
        raise ValueError("macro row public before the period it describes")
    _write(_root(root), MACRO, df, MACRO_SCHEMA, ["series", "period", "as_of"])


def _check_bars(df: pl.DataFrame) -> None:
    if df.filter(pl.col("as_of") < pl.col("day")).height:
        raise ValueError("bar knowable before its own day (as_of < day)")


def base_symbol(symbol: str) -> str:
    """'DITO#2' -> 'DITO'. Segment names are `<SYM>#<n>`, n >= 2."""
    return symbol.split(SEGMENT_SEP, 1)[0]


def _latest(r: Path, q: date, bases: list[str] | None) -> pl.DataFrame:
    """Newest revision per (symbol, day) with as_of <= q, all history, sorted."""
    df = _read(r, BARS, BAR_SCHEMA).filter(pl.col("as_of") <= q)
    if bases is not None:
        df = df.filter(pl.col("symbol").is_in(bases))
    return (df.sort(["symbol", "day", "as_of"])
              .unique(subset=["symbol", "day"], keep="last", maintain_order=True))


def classify(df: pl.DataFrame, threshold: float = BREAK_THRESHOLD
             ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Tag latest-revision bars (sorted by symbol, day) for decision 21: (valid, dropped).

    `dropped` holds rows with any OHLC <= 0 or null (never filled). On the valid rows adds
    `ratio` = close / previous valid close and, for a jump (|ratio - 1| > `threshold`):
    - `spike`: the next known bar reverses it to within `threshold` of the pre-jump close
      (a bad print): kept, not a break;
    - `brk`: the next known bar does not reverse it: the series is cut at the jump day;
    - `pending`: no next bar known yet: kept in the current segment until one is.
    Then `seg` (0, 1, ...) and `seg_symbol` (`SYM`, `SYM#2`, ...). Only rows in `df` are
    used, so a break is known once the bar after the jump is known (as_of), never earlier.
    """
    px = ["open", "high", "low", "close"]
    bad = pl.any_horizontal([pl.col(c).is_null() | (pl.col(c) <= 0) for c in px])
    df = df.with_columns(bad.alias("invalid"))
    ok = df.filter(~pl.col("invalid"))
    prev = pl.col("close").shift(1).over("symbol")
    nxt = pl.col("close").shift(-1).over("symbol")
    jump = ((pl.col("close") / prev - 1).abs() > threshold).fill_null(False)
    reverts = (nxt / prev - 1).abs() <= threshold
    ok = (ok.with_columns((pl.col("close") / prev).alias("ratio"), jump.alias("jump"),
                          (jump & nxt.is_null()).alias("pending"),
                          (jump & reverts.fill_null(False)).alias("spike"))
            .with_columns((pl.col("jump") & ~pl.col("spike") & ~pl.col("pending")
                           & ~pl.col("spike").shift(1).over("symbol").fill_null(False))
                          .alias("brk"))
            .with_columns(pl.col("brk").cast(pl.Int64).cum_sum().over("symbol").alias("seg")))
    seg_symbol = (pl.when(pl.col("seg") == 0).then(pl.col("symbol"))
                    .otherwise(pl.format("{}" + SEGMENT_SEP + "{}", "symbol", pl.col("seg") + 1)))
    ok = ok.with_columns(seg_symbol.alias("seg_symbol")).drop("jump", "invalid")
    return ok, df.filter(pl.col("invalid")).drop("invalid")


def _segment_table(ok: pl.DataFrame, listing: pl.DataFrame) -> pl.DataFrame:
    """One row per segment: symbol, base, listed_on, delisted_on, reason.

    A cut segment is delisted on the break day (the first day of the next segment), so,
    like any delisting here, its bars stop before delisted_on and universe() hands over
    from old to new on the break day with no overlap. The last segment keeps the base
    listing's delisted_on.
    """
    seg = (ok.group_by(["symbol", "seg", "seg_symbol"])
             .agg(pl.col("day").min().alias("first"))
             .sort(["symbol", "seg"])
             .with_columns(pl.col("first").shift(-1).over("symbol").alias("next_first")))
    seg = seg.join(listing.select("symbol", pl.col("listed_on").alias("base_listed"),
                                  pl.col("delisted_on").alias("base_delisted")),
                   on="symbol", how="left")
    return seg.select(
        pl.col("seg_symbol").alias("symbol"), pl.col("symbol").alias("base"),
        pl.when(pl.col("seg") == 0).then(pl.col("base_listed")).otherwise(pl.col("first"))
          .alias("listed_on"),
        pl.coalesce("next_first", "base_delisted").alias("delisted_on"),
        pl.when(pl.col("next_first").is_not_null()).then(pl.lit(BREAK_REASON))
          .when(pl.col("base_delisted").is_not_null()).then(pl.lit("listing"))
          .otherwise(None).alias("reason"),
    )


def segments(as_of: date, root: Path | str | None = None,
             threshold: float = BREAK_THRESHOLD) -> pl.DataFrame:
    """Segment listings known by `as_of`: symbol, base, listed_on, delisted_on, reason.

    Covers every listed base symbol (unsegmented names appear once, as themselves).
    reason is "corporate_action_break" for a series cut by decision 21.
    """
    r = _root(root)
    ok, _ = classify(_latest(r, as_of, None), threshold)
    lst = _read(r, LISTINGS, LISTING_SCHEMA)
    seg = _segment_table(ok, lst).filter(pl.col("base").is_in(lst["symbol"].to_list()))
    bare = lst.filter(~pl.col("symbol").is_in(seg["base"].to_list())).select(
        "symbol", pl.col("symbol").alias("base"), "listed_on", "delisted_on",
        pl.when(pl.col("delisted_on").is_not_null()).then(pl.lit("listing"))
          .otherwise(None).alias("reason"))
    return pl.concat([seg, bare.cast(seg.schema)]).sort("symbol")


def load_bars(symbols: list[str] | None, start: date, end: date, as_of: date | None = None,
              root: Path | str | None = None,
              threshold: float = BREAK_THRESHOLD) -> dict[str, list[Bar]]:
    """Bars for `symbols` (None = all) with start <= day <= end and as_of <= `as_of`.

    as_of=None means as_of=end: nothing published after the window is visible.
    Corrections: per (symbol, day) the newest version with as_of <= query as_of wins.
    Decision 21: bars with a zero or negative price are dropped (logged), and a series is
    cut at any close-to-close move beyond `threshold`; the later part is symbol `SYM#2`
    (then `#3`, ...) and the earlier part gets delisted_on = break day. Segments are found
    from all bars known by the query as_of, never from later ones, and do not depend on
    the [start, end] window. A jump is cut only once the next bar confirms it (a jump the
    next bar reverses is a bad print and is kept); see `classify`.
    """
    q = end if as_of is None else as_of
    r = _root(root)
    bases = None if symbols is None else sorted({base_symbol(s) for s in symbols})
    ok, dropped = classify(_latest(r, q, bases), threshold)
    if dropped.height:
        log.warning("dropped %d bars with zero or negative prices in %d symbols "
                    "(decision 21; see ttm.data.quality)",
                    dropped.height, dropped["symbol"].n_unique())
    delist = _segment_table(ok, _read(r, LISTINGS, LISTING_SCHEMA))
    known_delist = {s: d for s, d in zip(delist["symbol"], delist["delisted_on"], strict=True)
                    if d is not None and d <= q}
    df = ok.filter(pl.col("day").is_between(start, end))
    if symbols is not None:
        df = df.filter(pl.col("seg_symbol").is_in(list(symbols)))
    out: dict[str, list[Bar]] = {s: [] for s in (symbols or [])}
    for row in df.iter_rows(named=True):
        sym = row["seg_symbol"]
        out.setdefault(sym, []).append(Bar(
            symbol=sym, day=row["day"], open=row["open"], high=row["high"],
            low=row["low"], close=row["close"], volume=row["volume"], as_of=row["as_of"],
            delisted_on=known_delist.get(sym),
        ))
    return out


def universe(day: date, root: Path | str | None = None,
             threshold: float = BREAK_THRESHOLD) -> list[str]:
    """Symbols listed on `day`: listed_on <= day < delisted_on. Includes later-delisted names.

    Listing status on `day` is public on `day`, so no as_of argument is needed. Segments
    from decision 21 count as listings, using only bars known by `day`.
    """
    df = segments(day, root, threshold).filter(
        (pl.col("listed_on") <= day)
        & (pl.col("delisted_on").is_null() | (pl.col("delisted_on") > day)))
    return sorted(df["symbol"].to_list())


def listings(root: Path | str | None = None) -> pl.DataFrame:
    return _read(_root(root), LISTINGS, LISTING_SCHEMA)


def load_macro(series: list[str] | None, as_of: date, start: date | None = None,
               root: Path | str | None = None) -> dict[str, list[MacroPoint]]:
    """Macro points public by `as_of` (period >= start if given), newest vintage per period."""
    df = _read(_root(root), MACRO, MACRO_SCHEMA).filter(pl.col("as_of") <= as_of)
    if start is not None:
        df = df.filter(pl.col("period") >= start)
    if series is not None:
        df = df.filter(pl.col("series").is_in(list(series)))
    df = (df.sort(["series", "period", "as_of"])
            .unique(subset=["series", "period"], keep="last", maintain_order=True))
    out: dict[str, list[MacroPoint]] = {s: [] for s in (series or [])}
    for row in df.iter_rows(named=True):
        out.setdefault(row["series"], []).append(
            MacroPoint(row["series"], row["period"], row["value"], row["as_of"]))
    return out
