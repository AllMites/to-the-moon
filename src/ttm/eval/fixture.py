"""Small synthetic inputs in the shapes `python -m ttm.eval` reads (runs, preds, macro, bars, meta).

Seeded; the labels carry a weak link to the model probabilities so metrics are not degenerate.
This is test data, not a result.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

SYMBOLS = [f"S{i:02d}" for i in range(12)]
ARCHETYPES = ["momentum", "disposition", "buyhold"]
YEARS = list(range(2011, 2019))


def _days() -> list[date]:
    return [date(y, m, d) for y in YEARS for m in range(1, 13) for d in (3, 17)]


def make_fixture(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    days = _days()
    base = {y: float(0.25 + 0.01 * (y - 2011)) for y in YEARS}
    rows = []
    for d in days:
        for s in SYMBOLS:
            up = rng.random() < 0.3
            label = float(rng.normal(0.15 if up else -0.1, 0.2))
            p = float(np.clip(0.2 + 0.25 * up + rng.normal(0, 0.15), 0.01, 0.99))
            rows.append((s, d, d.year, label, p))
    lab = pl.DataFrame(rows, schema=["symbol", "day", "fold_year", "label", "p"], orient="row")
    b = lab["fold_year"].replace_strict(base, return_dtype=pl.Float64)
    preds = lab.select(
        "symbol", "day", pl.col("fold_year").cast(pl.Int32),
        pl.col("p").alias("p_out_1y"), pl.lit(None, pl.Float64).alias("p_out_10y"),
        pl.when(pl.col("p") > b + 0.1).then(0.25 * (pl.col("p") - b)).otherwise(0.0)
        .alias("model_weight"),
        pl.when(pl.col("p") > b + 0.1).then(pl.lit("buy"))
        .when(pl.col("p") < b - 0.1).then(pl.lit("sell")).otherwise(pl.lit("hold"))
        .alias("model_action"))
    runs = []
    for rid, arch in enumerate(ARCHETYPES):
        sub = lab.sample(fraction=0.35, seed=seed + rid)
        n = sub.height
        sell = rng.random(n) < 0.4
        runs.append(sub.select(
            pl.lit(rid, pl.Int64).alias("run_id"), pl.lit(arch).alias("archetype"),
            pl.lit(f"p={rid}").alias("params_id"), pl.lit(date(2011, 1, 3)).alias("start"),
            "symbol", "day").with_columns(
            pl.Series("action", np.where(sell, "sell", "buy")),
            pl.Series("weight", np.where(sell, 0.0, 0.1 + 0.05 * rid)),
            pl.lit(0.0).alias("notional"),
            pl.Series("executed", rng.random(n) < 0.9),
            (sub["label"] + rng.normal(0, 0.005, n)).alias("label_1y"),
            pl.lit(None, pl.Float64).alias("label_10y"),
            pl.lit(None, pl.Float64).alias("label_risk_1y"),
            pl.lit(None, pl.Float64).alias("label_risk_10y"),
            pl.lit("equal_weight").alias("benchmark")))
    macro_days = [date(2010, 1, 1) + timedelta(days=7 * k) for k in range(500)]
    macro = pl.DataFrame({
        "series": ["VIX"] * len(macro_days), "period": macro_days,
        "value": (15 + 10 * np.abs(np.sin(np.arange(len(macro_days)) / 20.0))).tolist(),
        "as_of": macro_days, "source": ["fred"] * len(macro_days)})
    bars = pl.DataFrame({
        "symbol": [s for s in SYMBOLS for _ in (0, 1)],
        "day": [d for _ in SYMBOLS for d in (days[0], days[-1])],
        "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "value": 1.0,
        "as_of": [d for _ in SYMBOLS for d in (days[0], days[-1])], "source": "pse_edge"})
    meta = {"folds": [{"test_year": y, "fitted": True, "base_rate_1y": base[y],
                       "base_rate_10y": None} for y in YEARS], "source": "fixture"}
    meta["importances_1y"] = {
        str(y): {"xr_mom_63": 0.4 - 0.01 * (y - 2011), "mom_63": 0.2, "xr_vol_63": 0.3,
                 "xr_ret_21": 0.1 + 0.01 * (y - 2011)} for y in YEARS}  # ttm.model key names
    # price-only model: the same rows with a noisier, slightly weaker probability
    noise = np.random.default_rng(seed + 99).normal(0, 0.08, preds.height)
    preds_price = preds.with_columns(
        (pl.col("p_out_1y") * 0.8 + 0.05 + pl.Series(noise)).clip(0.01, 0.99).alias("p_out_1y"))
    return {"runs": pl.concat(runs), "preds": preds, "macro": macro, "bars": bars, "meta": meta,
            "preds_price": preds_price, "meta_price": {k: v for k, v in meta.items()
                                                        if k != "importances_1y"}}
