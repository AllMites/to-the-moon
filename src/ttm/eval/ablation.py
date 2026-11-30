"""News ablation: the same decisions graded by a price-and-macro-only model and by the model
with news features added.

Paired design. Both models predict the same (symbol, day) rows from the same folds, so the two
sets of graded rows are inner-joined and every statistic and its difference is bootstrapped with
the SAME block draws (blocks = decision year, seeded; ttm.eval.stats). Differences are
news minus price-only: for Brier and ECE below zero favours news, for AUC and the mean return
gap above zero favours news. An interval that contains zero does not exclude "no effect".

Groups: ALL (every archetype) and each archetype alone. The news archetype is small, so its N and
number of year-blocks are carried in every row; read its intervals with that in mind.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from ttm.eval import stats
from ttm.eval.rows import ALL, outcomes

COLS = ["group", "metric", "n", "n_blocks", "estimate", "lo", "hi"]


@dataclass
class Ablation:
    table: pl.DataFrame
    settings: dict

    def get(self, group: str, metric: str) -> dict | None:
        r = self.table.filter((pl.col("group") == group) & (pl.col("metric") == metric))
        return r.row(0, named=True) if r.height else None


def _rec(out: list, group: str, metric: str, b: stats.Boot) -> None:
    out.append((group, metric, b.n, b.n_blocks, b.est, b.lo, b.hi))


def _prob(price: pl.DataFrame, news: pl.DataFrame, group: str, out: list, n_resamples: int,
          seed: int) -> None:
    """Brier, AUC, ECE for both models on the symbol-days both predicted, and the differences."""
    j = (outcomes(price).select("symbol", "day", "year", "y", pl.col("p_out").alias("p_price"))
         .join(outcomes(news).select("symbol", "day", pl.col("p_out").alias("p_news")),
               on=["symbol", "day"]))
    if j.height == 0:
        return
    y = j["y"].cast(pl.Float64).to_numpy()
    blocks = j["year"].to_numpy()
    one = np.ones(len(y))
    p = {"price": j["p_price"].to_numpy(), "news": j["p_news"].to_numpy()}
    br = stats.block_ratios({k: ((v - y) ** 2, one) for k, v in p.items()}, blocks,
                            n_resamples=n_resamples, seed=seed)
    auc = {k: stats.block_auc(v, y > 0.5, blocks, n_resamples=n_resamples, seed=seed)
           for k, v in p.items()}
    ece = {k: stats.block_ece(v, y, blocks, n_resamples=n_resamples, seed=seed)
           for k, v in p.items()}
    for name, d in (("brier", br), ("auc", auc), ("ece", ece)):
        _rec(out, group, f"{name}_price", d["price"])
        _rec(out, group, f"{name}_news", d["news"])
        _rec(out, group, f"{name}_diff", stats.diff_boot(d["news"], d["price"]))


def _gap(price: pl.DataFrame, news: pl.DataFrame, group: str, out: list, n_resamples: int,
         seed: int) -> None:
    """Mean return gap (model minus archetype) under each model, on the same decisions."""
    j = (price.select("run_id", "symbol", "day", "year", pl.col("gap").alias("g_price"))
         .join(news.select("run_id", "symbol", "day", pl.col("gap").alias("g_news")),
               on=["run_id", "symbol", "day"]))
    if j.height == 0:
        return
    one = np.ones(j.height)
    res = stats.block_ratios({"price": (j["g_price"].to_numpy(), one),
                              "news": (j["g_news"].to_numpy(), one)},
                             j["year"].to_numpy(), n_resamples=n_resamples, seed=seed)
    _rec(out, group, "gap_price", res["price"])
    _rec(out, group, "gap_news", res["news"])
    _rec(out, group, "gap_diff", stats.diff_boot(res["news"], res["price"]))


def ablate(rows_price: pl.DataFrame, rows_news: pl.DataFrame, *,
           n_resamples: int = stats.N_RESAMPLES, seed: int = stats.SEED) -> Ablation:
    out: list = []
    archs = sorted(set(rows_news["archetype"].unique().to_list())
                   & set(rows_price["archetype"].unique().to_list()))
    for g in [ALL, *archs]:
        pa = rows_price if g == ALL else rows_price.filter(pl.col("archetype") == g)
        na = rows_news if g == ALL else rows_news.filter(pl.col("archetype") == g)
        _prob(pa, na, g, out, n_resamples, seed)
        _gap(pa, na, g, out, n_resamples, seed)
    schema = dict(zip(COLS, [pl.Utf8] * 2 + [pl.Int64, pl.Int64] + [pl.Float64] * 3, strict=True))
    return Ablation(pl.DataFrame(out, schema=schema, orient="row"),
                    {"n_resamples": n_resamples, "seed": seed, "level": stats.LEVEL,
                     "blocks": "decision year", "diff": "news minus price-only"})
