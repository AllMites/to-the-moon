"""Row-level graded decisions (the grader's parquet tables are aggregates; bootstrapping by
decision year needs the rows).

`graded_rows` repeats the grader's definitions (ttm.grader.grade docstring) on the joined
frame from `ttm.grader.join`, one row per graded 1y decision:
    agree          model_action == action, or a sell where the model would hold nothing
    archetype_ret  label * weight           model_ret  label * model_w_lfl
    gap            model_ret - archetype_ret
    good           buy with label > 0, or sell with label < 0
    score          edge over the fold's training base rate (buy: p - b, sell: b - p)
`tests/eval` checks these rows reproduce the grader's own aggregates.
"""
from __future__ import annotations

import sys

import polars as pl

from ttm.grader.grade import join

ALL = "ALL"
H = "1y"


def vix_terciles(days: pl.Series, regimes: pl.DataFrame | None) -> pl.Series:
    """low / mid / high from the VIX on or before each day (cuts: 1/3 and 2/3 quantiles of the
    regimes series, as in the grader); 'na' when unknown or no regimes."""
    if regimes is None or regimes.height == 0:
        return pl.Series("regime", ["na"] * len(days))
    r = (regimes.select(pl.col("day").cast(pl.Date), pl.col("vix").cast(pl.Float64))
         .drop_nulls().unique("day", keep="last").sort("day"))
    if r.height == 0:
        return pl.Series("regime", ["na"] * len(days))
    lo, hi = r["vix"].quantile(1 / 3, "linear"), r["vix"].quantile(2 / 3, "linear")
    g = (pl.DataFrame({"day": days}).with_row_index("_i").sort("day")
         .join_asof(r, on="day", strategy="backward").sort("_i"))
    return g.select(
        pl.when(pl.col("vix").is_null()).then(pl.lit("na"))
        .when(pl.col("vix") <= lo).then(pl.lit("low"))
        .when(pl.col("vix") <= hi).then(pl.lit("mid"))
        .otherwise(pl.lit("high")).alias("regime"))["regime"]


def graded_rows(runs: pl.DataFrame, preds: pl.DataFrame, regimes: pl.DataFrame | None = None,
                base_rates: dict[int, float | None] | None = None,
                max_join_loss: float = 0.05) -> pl.DataFrame:
    """One row per graded 1y decision. base_rates = {fold_year: training base rate}."""
    j, _ = join(runs, preds, max_join_loss, (H,))
    g = j.filter(pl.col("executed") & pl.col(f"label_{H}").is_not_null() & pl.col("_pred"))
    g = g.with_columns(
        pl.col(f"label_{H}").alias("label"), pl.col(f"p_out_{H}").alias("p_out"),
        pl.col("day").dt.year().alias("year"), pl.col("day").dt.month().alias("month"))
    tab = pl.DataFrame(
        [(int(y), float(b)) for y, b in (base_rates or {}).items() if b is not None],
        schema={"fold_year": g.schema["fold_year"], "base": pl.Float64}, orient="row")
    g = g.join(tab, on="fold_year", how="left")
    miss = g["base"].null_count()
    if miss:  # loud, as in the grader: a 0.5 base rate changes the naive Brier and luck/skill
        print(f"warning: no training base rate for {miss} of {g.height} graded rows; "
              "scoring them against 0.5", file=sys.stderr)
    g = g.with_columns(pl.col("base").fill_null(0.5))
    g = g.with_columns(
        ((pl.col("model_action") == pl.col("action"))
         | ((pl.col("action") == "sell") & (pl.col("model_w_lfl") == 0)).fill_null(False))
        .alias("agree"),
        (pl.col("label") * pl.col("weight")).alias("archetype_ret"),
        (pl.col("label") * pl.col("model_w_lfl")).alias("model_ret"),
        (pl.col("label") * (pl.col("model_w_lfl") - pl.col("weight"))).alias("gap"),
        pl.when(pl.col("action") == "sell").then(pl.col("label") < 0)
        .otherwise(pl.col("label") > 0).alias("good"),
        pl.when(pl.col("action") == "sell").then(pl.col("base") - pl.col("p_out"))
        .otherwise(pl.col("p_out") - pl.col("base")).alias("score"),
    )
    g = g.with_columns(vix_terciles(g["day"], regimes).alias("vix_regime"))
    return g.select("archetype", "run_id", "symbol", "day", "year", "month", "fold_year",
                    "action", "weight", "label", "p_out", "base", "model_w_lfl", "agree",
                    "archetype_ret", "model_ret", "gap", "good", "score", "vix_regime")


def outcomes(rows: pl.DataFrame) -> pl.DataFrame:
    """One row per (symbol, day) with a prediction: p, outperformed (mean label over the
    decisions that share it > 0, as in the grader's calibration), the fold base rate."""
    return (rows.filter(pl.col("p_out").is_not_null())
            .group_by("symbol", "day").agg(
                pl.col("p_out").first(), pl.col("base").first(), pl.col("fold_year").first(),
                pl.col("year").first(), pl.col("month").first(),
                (pl.col("label").mean() > 0).alias("y"))
            .sort("symbol", "day"))


def with_all(rows: pl.DataFrame) -> pl.DataFrame:
    """Rows plus a copy labelled ALL (archetype pooled)."""
    return pl.concat([rows, rows.with_columns(pl.lit(ALL).alias("archetype"))])
