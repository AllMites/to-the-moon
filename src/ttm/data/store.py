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
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from ttm.contracts import Bar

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


def load_bars(symbols: list[str] | None, start: date, end: date, as_of: date | None = None,
              root: Path | str | None = None) -> dict[str, list[Bar]]:
    """Bars for `symbols` (None = all) with start <= day <= end and as_of <= `as_of`.

    as_of=None means as_of=end: nothing published after the window is visible.
    Corrections: per (symbol, day) the newest version with as_of <= query as_of wins.
    """
    q = end if as_of is None else as_of
    r = _root(root)
    df = _read(r, BARS, BAR_SCHEMA).filter(
        pl.col("day").is_between(start, end) & (pl.col("as_of") <= q))
    if symbols is not None:
        df = df.filter(pl.col("symbol").is_in(list(symbols)))
    df = (df.sort(["symbol", "day", "as_of"])
            .unique(subset=["symbol", "day"], keep="last", maintain_order=True))
    known_delist = {s: d for s, d in _delistings(r).items() if d <= q}
    out: dict[str, list[Bar]] = {s: [] for s in (symbols or [])}
    for row in df.iter_rows(named=True):
        out.setdefault(row["symbol"], []).append(Bar(
            symbol=row["symbol"], day=row["day"], open=row["open"], high=row["high"],
            low=row["low"], close=row["close"], volume=row["volume"], as_of=row["as_of"],
            delisted_on=known_delist.get(row["symbol"]),
        ))
    return out


def _delistings(root: Path) -> dict[str, date]:
    df = _read(root, LISTINGS, LISTING_SCHEMA).filter(pl.col("delisted_on").is_not_null())
    return dict(zip(df["symbol"], df["delisted_on"]))


def universe(day: date, root: Path | str | None = None) -> list[str]:
    """Symbols listed on `day`: listed_on <= day < delisted_on. Includes later-delisted names.

    Listing status on `day` is public on `day`, so no as_of argument is needed.
    """
    df = _read(_root(root), LISTINGS, LISTING_SCHEMA).filter(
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
