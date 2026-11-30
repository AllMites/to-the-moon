"""Grade archetype decisions against the walk-forward model (feasibility doc section 6, Stage C).

Inputs
- runs: the `python -m ttm.runs` table (run_id, archetype, params_id, symbol, day, action,
  weight, notional, executed, label_1y, label_10y, label_risk_*, benchmark).
- preds: lane M predictions, one row per (symbol, day): symbol, day, fold_year, p_out_1y,
  p_out_10y (nullable), model_weight, model_action ('buy' | 'sell' | 'hold').
- regimes (optional): frame with columns day, vix (VIX close per day). Without it the regime
  split is calendar year only.

Horizons (decision 20)
- Only 1y is graded by default. `horizons=("1y", "10y")` (CLI `--horizons 1y,10y`) adds 10y,
  but 10y has no honest out-of-sample: 10y labels exist only for decisions through ~2016 and
  10y models can only be trained from ~2020, so 10y rows are a limit, not a result.

Join and exclusions
- runs are left-joined to preds on (symbol, day). preds must be unique on that key.
- Graded rows, per graded horizon h: executed, label_h not null, a prediction exists,
  and for luck-vs-skill also p_out_h not null. Everything else is counted in `exclusions`.
- Join check: among executed rows with a non-null label at a graded horizon, if the share with no
  prediction exceeds `max_join_loss` (default 5%) `JoinLossError` is raised with the share.
  Walk-forward leaves the first training years without out-of-sample predictions, so on
  real data restrict runs to predicted years or raise the threshold knowingly.

Like-for-like weights (decision 22)
The archetype's `weight` is a portfolio target weight; the model's `model_weight` is a
per-name size that is not budgeted across names. Before comparing, the model's weights are
rescaled to the archetype's gross exposure on that decision day:
    group G     = executed decisions of one run (run_id) on one day that have a prediction
                  with a non-null model_weight
    gross       = sum of the archetype's target weights over G
    model_w_lfl = model_weight * gross / sum(model_weight over G), and 0 when that sum is 0
So within each (run, day) the model spends exactly the archetype's gross on the same names,
split by its own conviction. G ignores label availability (a name without a label still uses
budget) and excludes unexecuted decisions (their target was never held). LIMIT: names the
archetype holds but did not trade that day are not in runs, so they are outside G on both
sides.

Metrics (every table has a horizon column; archetype "ALL" pools every archetype)
(a) agreement: a graded decision agrees when model_action == archetype action, or when the
    archetype sells and model_w_lfl == 0 (the model would not hold the name at all, the same
    or a smaller position). Archetype actions are only buy/sell (holds are not recorded by
    the runner), so a model "hold" on a buy is disagreement.
(b) return_gap: what following the model would have changed, per decision:
        archetype_ret = label_h * weight
        model_ret     = label_h * model_w_lfl
        gap           = model_ret - archetype_ret = label_h * (model_w_lfl - weight)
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
    decision = its edge over the fold's training base rate b (decision 22): p_out_h - b for a
    buy, b - p_out_h for a sell. `base_rates` = {horizon: {fold_year: b}} (the model's
    <preds>.meta.json folds carry base_rate_1y / base_rate_10y); a missing b falls back to 0.5
    with a printed warning. Among good outcomes: share_model_agreed (score >= 0, "skill") and
    share_model_below (score < 0, "luck").
(e) calibration: does p mean anything? Graded rows with a non-null p_out_h, deduplicated to
    one row per (symbol, day) (several decisions share one prediction; their labels differ
    only by each trade's fees, so outperformed = mean label over them > 0). p is binned into
    CALIBRATION_BINS equal-width bins on [0, 1] (bin_lo inclusive; p = 1 goes in the top
    bin). Per horizon, fold_year (null = all folds pooled) and bin: n, mean_p,
    outperform_rate. A calibrated model has outperform_rate close to mean_p in every bin.

Deterministic: pure polars, every output sorted.
"""
from __future__ import annotations

import sys

import polars as pl

HORIZONS = ("1y", "10y")
DEFAULT_HORIZONS = ("1y",)
WARN_10Y = ("warning: 10y has no honest out-of-sample (decision 20): 10y labels exist only for "
            "decisions through ~2016 and 10y models train only from ~2020; treat 10y rows as a "
            "limit, not a result")
MAX_JOIN_LOSS = 0.05
CALIBRATION_BINS = 10
PRED_COLUMNS = ["symbol", "day", "fold_year", "p_out_1y", "p_out_10y", "model_weight",
                "model_action"]
RUN_COLUMNS = ["run_id", "archetype", "symbol", "day", "action", "weight", "executed", "label_1y",
               "label_10y"]
ALL = "ALL"


class JoinLossError(ValueError):
    """The runs-to-predictions join dropped more gradable rows than allowed."""


def _check(df: pl.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def _horizons(horizons) -> tuple[str, ...]:
    hs = tuple(h for h in HORIZONS if h in set(horizons))
    if not hs or len(hs) != len(set(horizons)):
        raise ValueError(f"horizons must be a non-empty subset of {HORIZONS}, got {horizons}")
    return hs


def join(runs: pl.DataFrame, preds: pl.DataFrame, max_join_loss: float = MAX_JOIN_LOSS,
         horizons=DEFAULT_HORIZONS) -> tuple[pl.DataFrame, float]:
    """Left-join runs to preds on (symbol, day); return (joined, loss share). Raises on loss.
    The joined frame carries model_w_lfl (see "Like-for-like weights")."""
    hs = _horizons(horizons)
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
                        & pl.any_horizontal(pl.col(f"label_{h}").is_not_null() for h in hs))
    lost = gradable["_pred"].is_null().sum()
    share = lost / gradable.height if gradable.height else 0.0
    if share > max_join_loss:
        raise JoinLossError(
            f"join runs->preds on (symbol, day) drops {lost} of {gradable.height} gradable "
            f"rows ({share:.1%}), above the {max_join_loss:.0%} limit")
    j = j.with_columns(pl.col("_pred").fill_null(False))
    return _like_for_like(j), share


def _like_for_like(j: pl.DataFrame) -> pl.DataFrame:
    """model_w_lfl: model weights rescaled to the archetype's gross per (run_id, day)."""
    inside = pl.col("executed") & pl.col("_pred") & pl.col("model_weight").is_not_null()
    grp = ["run_id", "day"]
    gross = pl.when(inside).then(pl.col("weight")).sum().over(grp)
    msum = pl.when(inside).then(pl.col("model_weight")).sum().over(grp)
    return j.with_columns(
        pl.when(~inside).then(None)
        .when(msum > 0).then(pl.col("model_weight") * gross / msum)
        .otherwise(0.0).cast(pl.Float64).alias("model_w_lfl"))


def _long(j: pl.DataFrame, horizons: tuple[str, ...]) -> pl.DataFrame:
    """One row per (decision, horizon) with label, p_out and a graded flag."""
    parts = []
    for h in horizons:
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


def _calibration(g: pl.DataFrame) -> pl.DataFrame:
    keys = ["horizon", "fold_year"]
    c = (g.filter(pl.col("p_out").is_not_null())
         .group_by("horizon", "fold_year", "symbol", "day")
         .agg(pl.col("p_out").first(), (pl.col("label").mean() > 0).alias("out"))
         .with_columns((pl.col("p_out") * CALIBRATION_BINS).floor()
                       .clip(0, CALIBRATION_BINS - 1).cast(pl.Int32).alias("_b")))
    c = pl.concat([c, c.with_columns(pl.lit(None, c.schema["fold_year"]).alias("fold_year"))])
    return (c.group_by(*keys, "_b").agg(
        pl.len().alias("n"),
        pl.col("p_out").mean().alias("mean_p"),
        pl.col("out").cast(pl.Float64).mean().alias("outperform_rate"),
    ).with_columns(
        (pl.col("_b") / CALIBRATION_BINS).round(9).alias("bin_lo"),
        ((pl.col("_b") + 1) / CALIBRATION_BINS).round(9).alias("bin_hi"),
    ).sort(*keys, "_b", nulls_last=True)
     .select(*keys, "bin_lo", "bin_hi", "n", "mean_p", "outperform_rate"))


def base_rates_from_meta(meta: dict) -> dict[str, dict[int, float | None]]:
    """{horizon: {fold_year: training base rate}} from a model meta dict (fitted folds)."""
    return {h: {int(f["test_year"]): f.get(f"base_rate_{h}")
                for f in meta.get("folds", []) if f.get("fitted")} for h in HORIZONS}


def _with_base(g: pl.DataFrame, base_rates) -> pl.DataFrame:
    """Add `base`: the fold's training base rate, else 0.5 (printed warning when any missing)."""
    rows = [(h, int(y), float(b)) for h, per in (base_rates or {}).items()
            for y, b in per.items() if b is not None]
    tab = pl.DataFrame(rows, schema={"horizon": pl.Utf8, "fold_year": g.schema["fold_year"],
                                     "base": pl.Float64}, orient="row")
    g = g.join(tab, on=["horizon", "fold_year"], how="left")
    own = g.filter(pl.col("archetype") != ALL)  # ALL repeats every row
    miss = own["base"].is_null().sum()
    if miss:
        print(f"warning: luck/skill: no training base rate for {miss} of {own.height} graded "
              f"rows (none given or fold missing); scoring them against 0.5", file=sys.stderr)
    return g.with_columns(pl.col("base").fill_null(0.5))


def grade(runs: pl.DataFrame, preds: pl.DataFrame, regimes: pl.DataFrame | None = None,
          max_join_loss: float = MAX_JOIN_LOSS,
          horizons=DEFAULT_HORIZONS,
          base_rates: dict[str, dict[int, float | None]] | None = None
          ) -> dict[str, pl.DataFrame]:
    """Grade runs against preds. Returns tables: agreement, return_gap, by_regime,
    luck_skill, calibration, exclusions. Only 1y by default (decision 20). See the module
    docstring for definitions and limits."""
    hs = _horizons(horizons)
    j, _ = join(runs, preds, max_join_loss, hs)
    long = _long(j, hs)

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
        ((pl.col("model_action") == pl.col("action"))
         | ((pl.col("action") == "sell") & (pl.col("model_w_lfl") == 0)).fill_null(False))
        .alias("agree"),
        (pl.col("label") * pl.col("weight")).alias("archetype_ret"),
        (pl.col("label") * pl.col("model_w_lfl")).alias("model_ret"),
        (pl.col("label") * (pl.col("model_w_lfl") - pl.col("weight"))).alias("gap"),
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

    ls = _with_base(ga.filter(pl.col("p_out").is_not_null()), base_rates).with_columns(
        pl.when(pl.col("action") == "sell").then(pl.col("label") < 0)
        .otherwise(pl.col("label") > 0).alias("good"),
        # edge over the fold's base rate: a buy is backed when p >= base, a sell when p <= base
        pl.when(pl.col("action") == "sell").then(pl.col("base") - pl.col("p_out"))
        .otherwise(pl.col("p_out") - pl.col("base")).alias("score"),
    )
    luck_skill = (ls.group_by("archetype", "horizon").agg(
        pl.len().alias("n"),
        pl.col("good").sum().alias("n_good"),
        (pl.col("good") & (pl.col("score") >= 0)).sum().alias("n_good_model_agreed"),
        (pl.col("good") & (pl.col("score") < 0)).sum().alias("n_good_model_below"),
    ).with_columns(
        pl.when(pl.col("n_good") > 0).then(pl.col("n_good_model_agreed") / pl.col("n_good"))
        .alias("share_model_agreed"),
        pl.when(pl.col("n_good") > 0).then(pl.col("n_good_model_below") / pl.col("n_good"))
        .alias("share_model_below"),
    ).sort("archetype", "horizon"))

    return {"agreement": agreement, "return_gap": return_gap, "by_regime": by_regime,
            "luck_skill": luck_skill, "calibration": _calibration(g), "exclusions": excl}
