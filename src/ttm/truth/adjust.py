"""Total-return price frame: decision-21 segments plus corporate actions (lane T1).

returns(root, start, end) -> symbol, day, open, high, low, close, value, ret, oret.
Prices stay raw (as traded); only the returns are adjusted.

On an action day t (actions with as_of <= day t only), with m = share multiplier
(split: ratio; stock_div: 1 + ratio; several actions multiply) and c = cash per share:
    ret[t]  = m * (close[t] + c) / close[t-1] - 1
    oret[t] = m * (open[t]  + c) / open[t-1]  - 1
An action lands on the first bar on or after its ex_date. A split with no ex_date (EDGE
rarely states one) lands on the first bar d with as_of <= d <= as_of + SPLIT_WINDOW days
whose raw move is close to the split's implied move: |log(m * r)| < SPLIT_TOL * |log m|,
r = close[d] / close[d-1]. That uses only the action and prices known at the close of d.

Decision-21 breaks (ttm.data.store.classify) are kept exactly as the store cuts them,
except a break that an action explains: an action lands on the break day and the
adjusted return is within the break threshold. Then the later segment is stitched back
onto the earlier one under the earlier one's name (the base symbol for the first break).
Segments come from all bars known by `end` (as in store.load_bars); returns on day t use
actions public by t. First bar of a symbol: ret and oret are NaN.
Without truth/actions.parquet this is the store's own segments with plain returns.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from ttm.data import store
from ttm.truth import actions as act

SPLIT_WINDOW = 365     # days after as_of in which an undated split may land
SPLIT_TOL = 0.25       # share of |log m| the raw move may miss the implied move by
FAR = date(9999, 12, 31)
COLS = ["symbol", "day", "open", "high", "low", "close", "value", "ret", "oret"]


def _multiplier() -> pl.Expr:
    return (pl.when(pl.col("kind") == "split").then(pl.col("ratio"))
              .when(pl.col("kind") == "stock_div").then(1 + pl.col("ratio"))
              .otherwise(1.0))


def _place(bars: pl.DataFrame, acts: pl.DataFrame) -> pl.DataFrame:
    """Per (symbol, day) of a bar: m (share multiplier) and c (cash), point-in-time."""
    empty = pl.DataFrame(schema={"symbol": pl.Utf8, "day": pl.Date, "m": pl.Float64,
                                 "c": pl.Float64, "src": pl.Utf8})
    a = (acts.filter(pl.col("kind").is_in(["split", "stock_div", "cash_div"]))
             .with_columns(_multiplier().alias("m"), pl.col("cash").fill_null(0.0).alias("c")))
    if a.is_empty():
        return empty
    days = bars.select("symbol", "day", "r").sort(["symbol", "day"])

    dated = a.filter(pl.col("ex_date").is_not_null()).sort(["symbol", "ex_date"])
    placed = []
    if dated.height:
        on = dated.join_asof(days.rename({"day": "bar_day"}), left_on="ex_date",
                             right_on="bar_day", by="symbol", strategy="forward",
                             check_sortedness=False)
        placed.append(on.filter(pl.col("bar_day").is_not_null()
                                & (pl.col("as_of") <= pl.col("bar_day"))))
    undated = a.filter(pl.col("ex_date").is_null() & (pl.col("m") > 0)
                       & ((pl.col("m") - 1).abs() > 1e-12))
    if undated.height:
        cand = (undated.join(days.rename({"day": "bar_day"}), on="symbol")
                .filter((pl.col("bar_day") >= pl.col("as_of"))
                        & (pl.col("bar_day") <= pl.col("as_of") + timedelta(days=SPLIT_WINDOW))
                        & pl.col("r").is_not_null())
                .filter((pl.col("m") * pl.col("r")).log().abs()
                        < SPLIT_TOL * pl.col("m").log().abs())
                .sort("bar_day")
                .unique(subset=["symbol", "kind", "ratio", "as_of", "source"], keep="first",
                        maintain_order=True))
        placed.append(cand)
    if not placed:
        return empty
    cols = ["symbol", "bar_day", "m", "c", "source"]
    allp = pl.concat([p.select(cols) for p in placed])
    return (allp.group_by(["symbol", "bar_day"])
                .agg(pl.col("m").product(), pl.col("c").sum(),
                     pl.col("source").str.join(";").alias("src"))
                .rename({"bar_day": "day"}))


def frame(root: Path | str | None = None, end: date | None = None
          ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(bars with ret/oret and stitched names, breaks table). Full history up to `end`.

    breaks: symbol, day, ratio, store_symbol, explained (bool), action (source or null).
    """
    r = Path(root) if root is not None else store.default_root()
    q = end or FAR
    ok, _ = store.classify(store._latest(r, q, None))
    ok = ok.sort(["symbol", "day"]).with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("symbol")).alias("r"),
        (pl.col("open") / pl.col("open").shift(1).over("symbol")).alias("ro"))
    acts = act.load(r)
    if acts is None:
        acts = pl.DataFrame(schema=act.SCHEMA)
    adj = _place(ok, acts)
    ok = (ok.join(adj, on=["symbol", "day"], how="left")
            .with_columns(pl.col("m").fill_null(1.0), pl.col("c").fill_null(0.0)))
    prev_c = pl.col("close").shift(1).over("symbol")
    prev_o = pl.col("open").shift(1).over("symbol")
    ok = ok.with_columns(
        (pl.col("m") * (pl.col("close") + pl.col("c")) / prev_c - 1).alias("ret"),
        (pl.col("m") * (pl.col("open") + pl.col("c")) / prev_o - 1).alias("oret"))
    explained = (pl.col("brk") & pl.col("src").is_not_null()
                 & (pl.col("ret").abs() <= store.BREAK_THRESHOLD))
    ok = ok.with_columns(explained.alias("explained"))
    cut = pl.col("brk") & ~pl.col("explained")
    ok = ok.with_columns(cut.cast(pl.Int64).cum_sum().over("symbol").alias("grp"))
    ok = ok.with_columns(pl.col("seg_symbol").first().over(["symbol", "grp"]).alias("out"))
    first = pl.col("day") == pl.col("day").min().over("out")
    nan = pl.lit(math.nan)
    ok = ok.with_columns(pl.when(first).then(nan).otherwise(pl.col("ret")).alias("ret"),
                         pl.when(first).then(nan).otherwise(pl.col("oret")).alias("oret"))
    breaks = ok.filter(pl.col("brk")).select(
        "symbol", "day", "ratio", pl.col("seg_symbol").alias("store_symbol"), "explained",
        pl.when(pl.col("explained")).then(pl.col("src")).alias("action"))
    return ok, breaks


def returns(root: Path | str | None = None, start: date | None = None,
            end: date | None = None) -> pl.DataFrame:
    """Total-return frame: symbol, day, open, high, low, close, value, ret, oret.

    Rows are bars with start <= day <= end; returns use the whole history before start.
    """
    ok, _ = frame(root, end)
    if start is not None:
        ok = ok.filter(pl.col("day") >= start)
    if end is not None:
        ok = ok.filter(pl.col("day") <= end)
    return (ok.select(pl.col("out").alias("symbol"), *COLS[1:])
              .with_columns(pl.col("ret").fill_null(math.nan),
                            pl.col("oret").fill_null(math.nan))
              .sort(["symbol", "day"]))
