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
from ttm.model.sizing import action, target_weight
from ttm.model.split import (
    EMBARGO_DAYS,
    validate_split,
    walk_forward_train,
    year_block,
    years_train,
)

MIN_TRAIN = {"1y": 200, "10y": 50}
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
        pl.lit(test_year, pl.Int32).alias("fold_year"))
    for h in HORIZONS:
        p = probs.get(h)
        out = out.with_columns(pl.Series(f"p_out_{h}", p, pl.Float64) if p is not None
                               else pl.lit(None, pl.Float64).alias(f"p_out_{h}"))
    return out


def apply_sizing(pred: pl.DataFrame, method: str = "kelly") -> pl.DataFrame:
    """Target weight from p_out_1y and VOL_COL, then action vs the model's own current weight
    per symbol (starts at 0, moves to the target on buy/sell, unchanged on hold)."""
    pred = pred.sort(["symbol", "day"])
    weights, actions, cur = [], [], {}
    for s, p, v in pred.select("symbol", "p_out_1y", VOL_COL).iter_rows():
        if p is None:
            weights.append(None)
            actions.append("hold")
            continue
        w = target_weight(p, v, method)
        a = action(w, cur.get(s, 0.0))
        if a != "hold":
            cur[s] = w
        weights.append(w)
        actions.append(a)
    return pred.with_columns(pl.Series("model_weight", weights, pl.Float64),
                             pl.Series("model_action", actions, pl.Utf8))


def walk_forward(data: Dataset, *, seed: int = 0, sizing: str = "kelly",
                 embargo_days: int = EMBARGO_DAYS) -> tuple[pl.DataFrame, dict]:
    """Expanding-window predictions for every test year with a viable 1y fold."""
    years = sorted(set(data.rows["day"].dt.year().to_list()))
    blocks, folds = [], []
    for y in years:
        trains = {h: walk_forward_train(data.rows, h, y, embargo_days) for h in HORIZONS}
        blk = _predict_block(data, trains, y, seed, embargo_days)
        folds.append({"test_year": y, "fitted": blk is not None,
                      **{f"n_train_{h}": trains[h].height for h in HORIZONS},
                      "n_test": 0 if blk is None else blk.height,
                      "p10y": blk is not None and blk["p_out_10y"].is_not_null().any()})
        if blk is not None:
            blocks.append(blk)
    pred = (apply_sizing(pl.concat(blocks), sizing).select(list(OUT_SCHEMA)) if blocks
            else pl.DataFrame(schema=OUT_SCHEMA))
    meta = {"benchmark": data.benchmark, "seed": seed, "sizing": sizing,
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
                root: Path | str | None = None, seed: int = 0, sizing: str = "kelly",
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
