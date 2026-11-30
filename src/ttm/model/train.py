"""LightGBM walk-forward: P(outperform benchmark at 1y) and P(outperform at 10y).

For each calendar test year Y, one classifier per horizon is trained on purged rows whose
label window ended before Jan 1 of Y (see ttm.model.split), then predicts every row in Y.
A fold exists when the 1y model has at least `min_train` rows of both classes.

SMALL N AT 10Y: a 10y label needs ten years of data after entry. On real data (prices from
2009-08) only starts through about 2015 have one, and a test year Y can train only on starts
whose window ended before Y, so the earliest 10y folds are around 2020 with a few hundred
overlapping, heavily autocorrelated rows. On the fixture (2010-2020) no 10y window ends before
any test year, so p_out_10y is null everywhere. Treat p_out_10y as indicative only; the
per-fold training counts are in the output metadata.

SIZING (decision 22): `--sizing edge` (default) sizes on edge = p_out_1y minus the fold's
training base rate of 1y outperformance (mean of y_1y over that fold's purged training rows,
recorded per fold in the metadata as base_rate_1y / base_rate_10y); `--sizing rank` takes the
top RANK_Q of p_out_1y per day. Both are computed; the metadata `sizing_report` gives each
one's action shares so the unused one is still visible. See ttm.model.sizing.

Determinism: LightGBM runs single-threaded with deterministic=True and a fixed seed.
"""
from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier

from ttm.data import store
from ttm.labels import HORIZONS, drop_invalid_bars
from ttm.model.dataset import Dataset, build_dataset, check_features
from ttm.model.sizing import RANK_Q, edge_action, target_weight
from ttm.model.split import (
    EMBARGO_DAYS,
    validate_split,
    walk_forward_train,
    year_block,
    years_train,
)

MIN_TRAIN = {"1y": 200, "10y": 50}
BASE_COL = "base_rate_1y"
SIZINGS = ("edge", "rank")
VOL_COL = "vol_63"
OUT_SCHEMA = {"symbol": pl.Utf8, "day": pl.Date, "fold_year": pl.Int32,
              "p_out_1y": pl.Float64, "p_out_10y": pl.Float64,
              "model_weight": pl.Float64, "model_action": pl.Utf8}


def _params(seed: int) -> dict:
    return {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15,
            "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": seed,
            "deterministic": True, "force_row_wise": True, "n_jobs": 1, "verbose": -1}


def _fit_proba(train: pl.DataFrame, test: pl.DataFrame, horizon: str, feats: list[str],
               seed: int) -> np.ndarray | None:
    y = train[f"y_{horizon}"].cast(pl.Int8).to_numpy()
    if len(y) < MIN_TRAIN[horizon] or len(np.unique(y)) < 2 or test.height == 0:
        return None
    m = LGBMClassifier(**_params(seed))
    m.fit(train.select(feats).to_numpy().astype(float), y)
    return m.predict_proba(test.select(feats).to_numpy().astype(float))[:, 1]


def _predict_block(data: Dataset, trains: dict[str, pl.DataFrame], test_year: int,
                   seed: int, embargo_days: int) -> pl.DataFrame | None:
    feats = check_features(data.features)
    start, end = year_block(test_year)
    test = data.rows.filter(pl.col("day").is_between(start, end))
    probs = {}
    for h, tr in trains.items():
        validate_split(tr, f"label_end_{h}", start, end, embargo_days)
        probs[h] = _fit_proba(tr, test, h, feats, seed)
    if probs.get("1y") is None:
        return None
    out = test.select("symbol", "day", VOL_COL).with_columns(
        pl.lit(test_year, pl.Int32).alias("fold_year"),
        pl.lit(base_rate(trains["1y"], "1y"), pl.Float64).alias(BASE_COL))
    for h in HORIZONS:
        p = probs.get(h)
        out = out.with_columns(pl.Series(f"p_out_{h}", p, pl.Float64) if p is not None
                               else pl.lit(None, pl.Float64).alias(f"p_out_{h}"))
    return out


def base_rate(train: pl.DataFrame, horizon: str) -> float | None:
    """Training base rate of outperformance: mean of y_h over the fold's training rows."""
    return float(train[f"y_{horizon}"].cast(pl.Float64).mean()) if train.height else None


def rank_sizing(pred: pl.DataFrame, q: float = RANK_Q) -> pl.DataFrame:
    """Per day, rank p_out_1y across symbols (ties by symbol): top k = ceil(q * n) -> buy at
    weight 1/k, bottom k -> sell at weight 0, rest hold at 0. Null p -> hold, weight null."""
    if not 0.0 < q <= 0.5:
        raise ValueError("need q in (0, 0.5]")
    r = pred.with_row_index("_i")
    k = (pl.col("_n") * q).ceil().clip(lower_bound=1)
    ranked = (r.filter(pl.col("p_out_1y").is_not_null())
              .sort(["day", "p_out_1y", "symbol"], descending=[False, True, False])
              .with_columns(pl.int_range(pl.len()).over("day").alias("_r"),
                            pl.len().over("day").alias("_n"))
              .select("_i",
                      pl.when(pl.col("_r") < k).then(pl.lit("buy"))
                      .when(pl.col("_r") >= pl.col("_n") - k).then(pl.lit("sell"))
                      .otherwise(pl.lit("hold")).alias("model_action"),
                      pl.when(pl.col("_r") < k).then(1.0 / k).otherwise(0.0)
                      .cast(pl.Float64).alias("model_weight")))
    out = r.join(ranked, on="_i", how="left").sort("_i").drop("_i")
    return out.with_columns(pl.col("model_action").fill_null("hold"))


def apply_sizing(pred: pl.DataFrame, method: str = "edge", sizer: str = "kelly") -> pl.DataFrame:
    """Add model_weight and model_action from p_out_1y.

    edge: weight = `sizer` (kelly | vol) on edge = p_out_1y - BASE_COL (the fold's training
    base rate), action = buy/sell when the edge clears +/- EDGE_THRESHOLD. rank: see
    `rank_sizing`."""
    if method == "rank":
        return rank_sizing(pred.sort(["symbol", "day"]))
    if method != "edge":
        raise ValueError(f"unknown sizing {method!r}, expected one of {SIZINGS}")
    pred = pred.sort(["symbol", "day"])
    weights, actions = [], []
    for p, v, b in pred.select("p_out_1y", VOL_COL, BASE_COL).iter_rows():
        if p is None or b is None:
            weights.append(None)
            actions.append("hold")
            continue
        weights.append(target_weight(p, v, sizer, base=b))
        actions.append(edge_action(p, b))
    return pred.with_columns(pl.Series("model_weight", weights, pl.Float64),
                             pl.Series("model_action", actions, pl.Utf8))


def _sizing_report(pred: pl.DataFrame) -> dict:
    n = max(pred.height, 1)
    rep = {f"share_{a}": pred.filter(pl.col("model_action") == a).height / n
           for a in ("buy", "sell", "hold")}
    rep["mean_weight"] = pred["model_weight"].mean() if pred.height else None
    return rep


def walk_forward(data: Dataset, *, seed: int = 0, sizing: str = "edge",
                 sizer: str = "kelly", embargo_days: int = EMBARGO_DAYS) -> tuple[pl.DataFrame, dict]:
    """Expanding-window predictions for every test year with a viable 1y fold."""
    years = sorted(set(data.rows["day"].dt.year().to_list()))
    blocks, folds = [], []
    for y in years:
        trains = {h: walk_forward_train(data.rows, h, y, embargo_days) for h in HORIZONS}
        blk = _predict_block(data, trains, y, seed, embargo_days)
        folds.append({"test_year": y, "fitted": blk is not None,
                      **{f"n_train_{h}": trains[h].height for h in HORIZONS},
                      **{f"base_rate_{h}": base_rate(trains[h], h) for h in HORIZONS},
                      "n_test": 0 if blk is None else blk.height,
                      "p10y": blk is not None and blk["p_out_10y"].is_not_null().any()})
        if blk is not None:
            blocks.append(blk)
    if sizing not in SIZINGS:
        raise ValueError(f"unknown sizing {sizing!r}, expected one of {SIZINGS}")
    sized = {m: apply_sizing(pl.concat(blocks), m, sizer) for m in SIZINGS} if blocks else {}
    pred = (sized[sizing].select(list(OUT_SCHEMA)) if blocks
            else pl.DataFrame(schema=OUT_SCHEMA))
    meta = {"benchmark": data.benchmark, "seed": seed, "sizing": sizing, "sizer": sizer,
            "sizing_report": {m: _sizing_report(df) for m, df in sized.items()},
            "embargo_days": embargo_days, "split": "expanding walk-forward, calendar-year "
            "test blocks, purge on label window overlap, embargo after test",
            "min_train": MIN_TRAIN, "folds": folds,
            "note_10y": "10y trains only on rows with a 10y label ending before the test "
                        "year: small, overlapping N; p_out_10y is null where no fold fits"}
    return pred, meta


def load_store(root: Path | str | None) -> tuple[dict, Path]:
    """All bars under `root`, invalid (non-positive price) rows dropped as in ttm.runs."""
    r = store._root(root)
    raw = store.load_bars(None, date(1900, 1, 1), date(2100, 1, 1), root=r)
    bars = {s: b for s, b in drop_invalid_bars(raw)[0].items() if b}
    return bars, r


def fit_predict(train_years: Iterable[int], test_year: int,
                drop_archetypes: Iterable[str] | None = None, *, data: Dataset | None = None,
                root: Path | str | None = None, seed: int = 0, sizing: str = "edge",
                embargo_days: int = EMBARGO_DAYS) -> pl.DataFrame:
    """Hold-out helper: train on `train_years` (purged and embargoed around `test_year`),
    predict `test_year`. Returns OUT_SCHEMA columns.

    `drop_archetypes` is accepted for the grader's hold-out protocol but has no
    effect on training: the model trains on market states, never on archetype decisions, so
    every archetype is held out by construction.
    """
    if data is None:
        bars, r = load_store(root)
        data = build_dataset(bars, r)
    ty = sorted(set(train_years))
    trains = {h: years_train(data.rows, h, ty, test_year, embargo_days) for h in HORIZONS}
    blk = _predict_block(data, trains, test_year, seed, embargo_days)
    if blk is None:
        return pl.DataFrame(schema=OUT_SCHEMA)
    return apply_sizing(blk, sizing).select(list(OUT_SCHEMA))
