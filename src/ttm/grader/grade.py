"""Grade archetype decisions against the walk-forward model (feasibility doc section 6, Stage C).

Inputs
- runs: the `python -m ttm.runs` table (run_id, archetype, params_id, symbol, day, action,
  weight, notional, executed, label_1y, label_10y, label_risk_*, benchmark).
- preds: lane M predictions, one row per (symbol, day): symbol, day, fold_year, p_out_1y,
  p_out_10y (nullable), model_weight, model_action ('buy' | 'sell' | 'hold').
- regimes (optional): frame with columns day, vix (VIX close per day). Without it the regime
  split is calendar year only.

Join and exclusions
- runs are left-joined to preds on (symbol, day). preds must be unique on that key.
- Graded rows, per horizon h in (1y, 10y): executed, label_h not null, a prediction exists,
  and for luck-vs-skill also p_out_h not null. Everything else is counted in `exclusions`.
- Join check: among executed rows with at least one non-null label, if the share with no
  prediction exceeds `max_join_loss` (default 5%) `JoinLossError` is raised with the share.
  Walk-forward leaves the first training years without out-of-sample predictions, so on
  real data restrict runs to predicted years or raise the threshold knowingly.

Metrics (every table has a horizon column; archetype "ALL" pools every archetype)
(a) agreement: share of graded decisions where model_action == archetype action. Archetype
    actions are only buy/sell (holds are not recorded by the runner), so a model "hold"
    always counts as disagreement.
(b) return_gap: what following the model would have changed, per decision:
        archetype_ret = label_h * weight
        model_ret     = label_h * model_weight
        gap           = model_ret - archetype_ret = label_h * (model_weight - weight)
    APPROXIMATION: label_h is the excess return of holding the symbol from that decision's
    execution, after the fees of the archetype's own traded notional. Scaling it by target
    weight treats the decision's payoff as exposure x excess return. LIMITS: (1) the label
    is for the archetype's trade; the counterfactual reuses it, so fees are NOT re-priced for
    the model's trade size (model_ret excludes its own fees; with model_weight 0 it pays
    none); (2) both legs ignore later rebalancing within the horizon; (3) overlapping
    decisions on the same symbol are counted once each, not netted; (4) weights are target
    weights, not the change, so a sell to weight 0 scores 0 for the archetype.
(c) by_regime: (a) and (b) split by regime_kind "year" (calendar year of the decision day)
    and "vix_tercile" (low / mid / high from the VIX value on or before the decision day;
    tercile cut points are the 1/3 and 2/3 quantiles of the regimes VIX series; "na" when
    no VIX is known). vix_tercile rows only when `regimes` is given.
(d) luck_skill: good outcome = buy with label > 0, or sell with label < 0. Model score of a
    decision = p_out_h for a buy, 1 - p_out_h for a sell. Among good outcomes:
    share_model_agreed (score >= 0.5, "skill") and share_model_below (score < 0.5, "luck").

Deterministic: pure polars, every output sorted.
"""
from __future__ import annotations

import polars as pl

HORIZONS = ("1y", "10y")
MAX_JOIN_LOSS = 0.05
PRED_COLUMNS = ["symbol", "day", "fold_year", "p_out_1y", "p_out_10y", "model_weight",
                "model_action"]
RUN_COLUMNS = ["archetype", "symbol", "day", "action", "weight", "executed", "label_1y",
               "label_10y"]
ALL = "ALL"


class JoinLossError(ValueError):
    """The runs-to-predictions join dropped more gradable rows than allowed."""


def _check(df: pl.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def join(runs: pl.DataFrame, preds: pl.DataFrame,
         max_join_loss: float = MAX_JOIN_LOSS) -> tuple[pl.DataFrame, float]:
    """Left-join runs to preds on (symbol, day); return (joined, loss share). Raises on loss."""
    _check(runs, RUN_COLUMNS, "runs")
    _check(preds, PRED_COLUMNS, "preds")
    preds = preds.select(PRED_COLUMNS).with_columns(pl.col("day").cast(pl.Date))
    dup = preds.select("symbol", "day").is_duplicated().sum()
    if dup:
        raise ValueError(f"preds has {dup} rows with a duplicate (symbol, day)")
    runs = runs.with_columns(pl.col("day").cast(pl.Date)).with_row_index("_row")
    j = runs.join(preds.with_columns(pl.lit(True).alias("_pred")), on=["symbol", "day"],
                  how="left").sort("_row")
    gradable = j.filter(pl.col("executed")
                        & (pl.col("label_1y").is_not_null() | pl.col("label_10y").is_not_null()))
    lost = gradable["_pred"].is_null().sum()
    share = lost / gradable.height if gradable.height else 0.0
    if share > max_join_loss:
        raise JoinLossError(
            f"join runs->preds on (symbol, day) drops {lost} of {gradable.height} gradable "
            f"rows ({share:.1%}), above the {max_join_loss:.0%} limit")
    return j.with_columns(pl.col("_pred").fill_null(False)), share


def _long(j: pl.DataFrame) -> pl.DataFrame:
    """One row per (decision, horizon) with label, p_out and a graded flag."""
    parts = []
    for h in HORIZONS:
        parts.append(j.with_columns(
            pl.lit(h).alias("horizon"),
            pl.col(f"label_{h}").alias("label"),
            pl.col(f"p_out_{h}").alias("p_out"),
        ))
    out = pl.concat(parts, how="vertical")
    return out.with_columns(
        (pl.col("executed") & pl.col("label").is_not_null() & pl.col("_pred")).alias("graded"),
        pl.col("day").dt.year().cast(pl.Utf8).alias("year"),
    )


def _with_all(df: pl.DataFrame) -> pl.DataFrame:
    return pl.concat([df, df.with_columns(pl.lit(ALL).alias("archetype"))], how="vertical")


def _agg(g: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    return (g.group_by(keys).agg(
        pl.len().alias("n"),
        pl.col("agree").sum().alias("n_agree"),
        pl.col("agree").mean().alias("agreement_rate"),
        pl.col("archetype_ret").mean().alias("mean_archetype_ret"),
        pl.col("model_ret").mean().alias("mean_model_ret"),
        pl.col("gap").mean().alias("mean_gap"),
        pl.col("gap").sum().alias("sum_gap"),
    ).sort(keys))


def _vix_terciles(g: pl.DataFrame, regimes: pl.DataFrame) -> pl.DataFrame:
    _check(regimes, ["day", "vix"], "regimes")
    r = (regimes.select(pl.col("day").cast(pl.Date), pl.col("vix").cast(pl.Float64))
         .drop_nulls().unique("day", keep="last").sort("day"))
    if r.height == 0:
        return g.with_columns(pl.lit("na").alias("regime"))
    lo, hi = r["vix"].quantile(1 / 3, "linear"), r["vix"].quantile(2 / 3, "linear")
    g = g.with_row_index("_i").sort("day").join_asof(r, on="day", strategy="backward").sort("_i")
    return g.drop("_i").with_columns(
        pl.when(pl.col("vix").is_null()).then(pl.lit("na"))
        .when(pl.col("vix") <= lo).then(pl.lit("low"))
        .when(pl.col("vix") <= hi).then(pl.lit("mid"))
        .otherwise(pl.lit("high")).alias("regime")).drop("vix")


def grade(runs: pl.DataFrame, preds: pl.DataFrame, regimes: pl.DataFrame | None = None,
          max_join_loss: float = MAX_JOIN_LOSS) -> dict[str, pl.DataFrame]:
    """Grade runs against preds. Returns tables: agreement, return_gap, by_regime,
    luck_skill, exclusions. See the module docstring for definitions and limits."""
    j, _ = join(runs, preds, max_join_loss)
    long = _long(j)

    excl = (_with_all(long).group_by("archetype", "horizon").agg(
        pl.len().alias("n_total"),
        (~pl.col("executed")).sum().alias("n_unexecuted"),
        (pl.col("executed") & pl.col("label").is_null()).sum().alias("n_null_label"),
        (pl.col("executed") & pl.col("label").is_not_null() & ~pl.col("_pred")).sum()
        .alias("n_no_prediction"),
        pl.col("graded").sum().alias("n_graded"),
        (pl.col("graded") & pl.col("p_out").is_null()).sum().alias("n_null_p_out"),
    ).sort("archetype", "horizon"))

    g = long.filter(pl.col("graded")).with_columns(
        (pl.col("model_action") == pl.col("action")).alias("agree"),
        (pl.col("label") * pl.col("weight")).alias("archetype_ret"),
        (pl.col("label") * pl.col("model_weight")).alias("model_ret"),
        (pl.col("label") * (pl.col("model_weight") - pl.col("weight"))).alias("gap"),
    )
    ga = _with_all(g)
    base = _agg(ga, ["archetype", "horizon"])
    agreement = base.select("archetype", "horizon", "n", "n_agree", "agreement_rate")
    return_gap = base.select("archetype", "horizon", "n", "mean_archetype_ret",
                             "mean_model_ret", "mean_gap", "sum_gap")

    regs = [ga.with_columns(pl.lit("year").alias("regime_kind"), pl.col("year").alias("regime"))]
    if regimes is not None:
        regs.append(_vix_terciles(ga, regimes).with_columns(
            pl.lit("vix_tercile").alias("regime_kind")))
    by_regime = _agg(pl.concat(regs, how="diagonal"),
                     ["archetype", "horizon", "regime_kind", "regime"])

    ls = ga.filter(pl.col("p_out").is_not_null()).with_columns(
        pl.when(pl.col("action") == "sell").then(pl.col("label") < 0)
        .otherwise(pl.col("label") > 0).alias("good"),
        pl.when(pl.col("action") == "sell").then(1 - pl.col("p_out"))
        .otherwise(pl.col("p_out")).alias("score"),
    )
    luck_skill = (ls.group_by("archetype", "horizon").agg(
        pl.len().alias("n"),
        pl.col("good").sum().alias("n_good"),
        (pl.col("good") & (pl.col("score") >= 0.5)).sum().alias("n_good_model_agreed"),
        (pl.col("good") & (pl.col("score") < 0.5)).sum().alias("n_good_model_below"),
    ).with_columns(
        pl.when(pl.col("n_good") > 0).then(pl.col("n_good_model_agreed") / pl.col("n_good"))
        .alias("share_model_agreed"),
        pl.when(pl.col("n_good") > 0).then(pl.col("n_good_model_below") / pl.col("n_good"))
        .alias("share_model_below"),
    ).sort("archetype", "horizon"))

    return {"agreement": agreement, "return_gap": return_gap, "by_regime": by_regime,
            "luck_skill": luck_skill, "exclusions": excl}
