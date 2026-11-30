"""All statistics for the paper, as one long table `stats` (scope, group, metric, n, n_blocks,
estimate, lo, hi) plus a few arrays for plots. Every interval is a 95 percent percentile
interval from a seeded block bootstrap.

Scopes
- archetype   blocks = decision year; group = archetype or ALL
- vix_tercile blocks = decision year; group = low / mid / high (ALL archetypes)
- year        blocks = decision month within the year (one year cannot resample years)
- model       probability metrics on one row per (symbol, day); blocks = decision year
- model_year  as model, per fold year, blocks = decision month

Held-out years: the model is an expanding walk-forward. Every prediction for fold year Y comes
from a model fitted on rows whose label window ended before Y (purged, embargoed), so every
graded row is already out of sample in time. There is no separate held-out-year subset.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from ttm.eval import stats
from ttm.eval.rows import ALL, outcomes, with_all

COLS = ["scope", "group", "metric", "n", "n_blocks", "estimate", "lo", "hi"]
CAL_BINS = 10


@dataclass
class Results:
    stats: pl.DataFrame
    calibration: pl.DataFrame
    pooled_rate: float
    ece: float | None
    n_outcomes: int
    n_rows: int
    years: list[int]
    fold_years: list[int]
    settings: dict = field(default_factory=dict)

    def get(self, scope: str, group: str, metric: str) -> dict | None:
        r = self.stats.filter((pl.col("scope") == scope) & (pl.col("group") == group)
                              & (pl.col("metric") == metric))
        return r.row(0, named=True) if r.height else None


def _rec(out: list, scope: str, group: str, metric: str, b: stats.Boot) -> None:
    out.append((scope, group, metric, b.n, b.n_blocks, b.est, b.lo, b.hi))


def _decision_stats(df: pl.DataFrame, blocks: str, scope: str, group: str, out: list,
                    n_resamples: int, seed: int) -> None:
    """agreement, mean gap, mean returns, share model agreed on good outcomes."""
    n = df.height
    one = np.ones(n)
    gl = df.filter(pl.col("p_out").is_not_null())
    specs = {
        "agreement_rate": (df["agree"].cast(pl.Float64).to_numpy(), one),
        "mean_return_gap": (df["gap"].to_numpy(), one),
        "mean_archetype_ret": (df["archetype_ret"].to_numpy(), one),
        "mean_model_ret": (df["model_ret"].to_numpy(), one),
    }
    res = stats.block_ratios(specs, df[blocks].to_numpy(), n_resamples=n_resamples, seed=seed)
    for k, b in res.items():
        _rec(out, scope, group, k, b)
    sk = stats.block_ratio(
        (gl["good"] & (gl["score"] >= 0)).cast(pl.Float64).to_numpy(),
        gl["good"].cast(pl.Float64).to_numpy(), gl[blocks].to_numpy(),
        n_resamples=n_resamples, seed=seed)
    sk.n = int(gl["good"].sum())
    _rec(out, scope, group, "share_model_agreed_good", sk)


def _prob_stats(o: pl.DataFrame, blocks: str, scope: str, group: str, out: list,
                n_resamples: int, seed: int) -> None:
    """Brier (model, naive base rate, difference), AUC and accuracy of p_out vs outperformance."""
    if o.height == 0:
        return
    p, b = o["p_out"].to_numpy(), o["base"].to_numpy()
    y = o["y"].cast(pl.Float64).to_numpy()
    one = np.ones(len(y))
    res = stats.block_ratios({
        "brier_model": ((p - y) ** 2, one), "brier_naive": ((b - y) ** 2, one),
        "accuracy_model": (((p >= 0.5) == (y > 0.5)).astype(float), one),
        "accuracy_naive": (((b >= 0.5) == (y > 0.5)).astype(float), one),
        "base_rate_outperform": (y, one),
    }, o[blocks].to_numpy(), n_resamples=n_resamples, seed=seed)
    for k, v in res.items():
        _rec(out, scope, group, k, v)
    _rec(out, scope, group, "brier_improvement", stats.diff_boot(res["brier_naive"],
                                                                res["brier_model"]))
    _rec(out, scope, group, "auc", stats.block_auc(p, y > 0.5, o[blocks].to_numpy(),
                                                   n_resamples=n_resamples, seed=seed))


def _calibration(o: pl.DataFrame) -> tuple[pl.DataFrame, float, float | None]:
    schema = {"bin_lo": pl.Float64, "bin_hi": pl.Float64, "n": pl.UInt32,
              "mean_p": pl.Float64, "outperform_rate": pl.Float64}
    if o.height == 0:
        return pl.DataFrame(schema=schema), float("nan"), None
    c = (o.with_columns((pl.col("p_out") * CAL_BINS).floor().clip(0, CAL_BINS - 1)
                        .cast(pl.Int32).alias("_b"))
         .group_by("_b").agg(pl.len().cast(pl.UInt32).alias("n"), pl.col("p_out").mean()
                             .alias("mean_p"),
                             pl.col("y").cast(pl.Float64).mean().alias("outperform_rate"))
         .sort("_b").with_columns((pl.col("_b") / CAL_BINS).alias("bin_lo"),
                                  ((pl.col("_b") + 1) / CAL_BINS).alias("bin_hi"))
         .select(list(schema)))
    ece = float((c["n"] * (c["mean_p"] - c["outperform_rate"]).abs()).sum() / c["n"].sum())
    return c, float(o["y"].cast(pl.Float64).mean()), ece


def analyse(rows: pl.DataFrame, *, n_resamples: int = stats.N_RESAMPLES,
            seed: int = stats.SEED) -> Results:
    ra = with_all(rows)
    out: list = []
    for arch in sorted(ra["archetype"].unique().to_list(), key=lambda a: (a != ALL, a)):
        _decision_stats(ra.filter(pl.col("archetype") == arch), "year", "archetype", arch, out,
                        n_resamples, seed)
    for reg in ("low", "mid", "high"):
        sub = rows.filter(pl.col("vix_regime") == reg)
        if sub.height:
            _decision_stats(sub, "year", "vix_tercile", reg, out, n_resamples, seed)
    for y in sorted(rows["year"].unique().to_list()):
        _decision_stats(rows.filter(pl.col("year") == y), "month", "year", str(y), out,
                        n_resamples, seed)
    o = outcomes(rows)
    _prob_stats(o, "year", "model", ALL, out, n_resamples, seed)
    for y in sorted(o["fold_year"].unique().to_list()):
        _prob_stats(o.filter(pl.col("fold_year") == y), "month", "model_year", str(y), out,
                    n_resamples, seed)
    cal, pooled, ece = _calibration(o)
    st = pl.DataFrame(out, schema=dict(zip(COLS, [pl.Utf8] * 3 + [pl.Int64, pl.Int64]
                                           + [pl.Float64] * 3, strict=True)), orient="row")
    return Results(
        st, cal, pooled, ece, o.height, rows.height, sorted(rows["year"].unique().to_list()),
        sorted(o["fold_year"].unique().to_list()),
        {"n_resamples": n_resamples, "seed": seed, "level": stats.LEVEL,
         "blocks": "decision year (month within year for per-year rows)"})
