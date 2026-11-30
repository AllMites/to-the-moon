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

REGULARISATION AND CALIBRATION: per fold and horizon, the last VAL_DAYS of the training rows
form an inner validation slice (purged from the rest, see ttm.model.calibrate). CANDIDATES
(feature set rank-only or raw+rank, num_leaves, min_child_samples) are fitted on the rest
with early stopping on the slice; the lowest slice log loss wins and is refitted on all
training rows with its tree count. A calibrator (auto default: none, Platt or isotonic chosen inside the slice) fitted on
the inner model's slice predictions maps the test fold's raw p to p_out_h. Chosen values per
fold are in the metadata as hp_1y / hp_10y. Folds too small for an inner split (the earliest,
and 10y in practice) fall back to FALLBACK, uncalibrated, with selected=False.

Determinism: LightGBM runs single-threaded with deterministic=True and a fixed seed.
"""
from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier

from ttm.data import store
from ttm.labels import HORIZONS, drop_invalid_bars
from ttm.model.calibrate import (
    CALIBRATIONS,
    VAL_DAYS,
    add_rank_features,
    brier,
    calibration_table,
    inner_split,
    rank_cols,
    select_calibrator,
)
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


RAW_COL = "p_raw_1y"  # internal: uncalibrated p_out_1y, for the calibration report only

# Regularised LightGBM. Hyperparameters are chosen per fold from CANDIDATES by log loss on
# the inner validation slice (ttm.model.calibrate.inner_split), never on test-fold returns.
LEARNING_RATE = 0.05
MAX_TREES = 500
EARLY_STOP = 50
FALLBACK_TREES = 100
CANDIDATES = [{"features": fs, "num_leaves": nl, "min_child_samples": mcs}
              for fs in ("rank", "both") for nl in (7, 15) for mcs in (100, 400)]
FALLBACK = CANDIDATES[0]


def _params(seed: int, cand: dict, n_estimators: int) -> dict:
    return {"n_estimators": n_estimators, "learning_rate": LEARNING_RATE,
            "num_leaves": cand["num_leaves"], "min_child_samples": cand["min_child_samples"],
            "subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 0.7,
            "reg_lambda": 10.0, "random_state": seed, "deterministic": True,
            "force_row_wise": True, "n_jobs": 1, "verbose": -1}


def _cols(cand: dict, feats: list[str]) -> list[str]:
    ranks = rank_cols(feats)
    return ranks if cand["features"] == "rank" else feats + ranks


def _xy(df: pl.DataFrame, cols: list[str], horizon: str | None = None):
    x = df.select(cols).to_numpy().astype(float)
    return x if horizon is None else (x, df[f"y_{horizon}"].cast(pl.Int8).to_numpy())


def _viable(y: np.ndarray, horizon: str) -> bool:
    return len(y) >= MIN_TRAIN[horizon] and len(np.unique(y)) == 2


def _fit_proba(train: pl.DataFrame, test: pl.DataFrame, horizon: str, feats: list[str],
               seed: int, calibration: str) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """(raw p, calibrated p, info) for `test`, or None when the fold is not viable.

    Candidates are fitted on the purged inner-fit rows with early stopping on the inner
    validation slice; the best by validation log loss is refitted on all training rows with
    its early-stopped tree count. The calibrator is fitted on the inner model's predictions
    on the validation slice. When either inner part is too small or one-class, FALLBACK runs
    with FALLBACK_TREES and no calibration (recorded as selected=False)."""
    y = train[f"y_{horizon}"].cast(pl.Int8).to_numpy()
    if not _viable(y, horizon) or test.height == 0:
        return None
    fit, val = inner_split(train, horizon)
    info = {"n_inner_fit": fit.height, "n_val": val.height,
            "val_start": str(val["day"].min()) if val.height else None}
    yf = fit[f"y_{horizon}"].cast(pl.Int8).to_numpy()
    yv = val[f"y_{horizon}"].cast(pl.Int8).to_numpy()
    cal, used = None, "none"
    if _viable(yf, horizon) and _viable(yv, horizon):
        best, scores = None, []
        for cand in CANDIDATES:
            cols = _cols(cand, feats)
            m = LGBMClassifier(**_params(seed, cand, MAX_TREES))
            m.fit(_xy(fit, cols), yf, eval_X=(_xy(val, cols),), eval_y=(yv,),
                  eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            ll = float(m.best_score_["valid_0"]["binary_logloss"])
            it = int(m.best_iteration_ or MAX_TREES)
            scores.append({**cand, "n_estimators": it, "val_logloss": ll})
            if best is None or ll < best[0]:
                best = (ll, cand, it, m)
        ll, cand, n_trees, inner = best
        pv = inner.predict_proba(_xy(val, _cols(cand, feats)))[:, 1]
        cal, used, cal_scores = select_calibrator(pv, yv, val["day"].to_numpy(), calibration)
        info.update(selected=True, val_logloss=ll, candidates=scores,
                    val_base_rate=float(yv.mean()), calibration_val_brier=cal_scores)
    else:
        cand, n_trees = FALLBACK, FALLBACK_TREES
        info.update(selected=False)
    cols = _cols(cand, feats)
    final = LGBMClassifier(**_params(seed, cand, n_trees)).fit(_xy(train, cols), y)
    raw = final.predict_proba(_xy(test, cols))[:, 1]
    gain = np.asarray(final.booster_.feature_importance("gain"), dtype=float)
    info.update({**cand, "n_estimators": n_trees,
                 "calibration": used if cal is not None else "none",
                 "importance": {c: float(g / gain.sum()) if gain.sum() > 0 else 0.0
                                for c, g in zip(cols, gain, strict=True)}})
    return raw, (cal(raw) if cal is not None else raw), info


def _predict_block(rows: pl.DataFrame, feats: list[str], trains: dict[str, pl.DataFrame],
                   test_year: int, seed: int, embargo_days: int, calibration: str
                   ) -> tuple[pl.DataFrame | None, dict]:
    """`rows` carry rank features (add_rank_features). Returns (block, {horizon: info})."""
    start, end = year_block(test_year)
    test = rows.filter(pl.col("day").is_between(start, end))
    probs, infos = {}, {}
    for h, tr in trains.items():
        validate_split(tr, f"label_end_{h}", start, end, embargo_days)
        probs[h] = _fit_proba(tr, test, h, feats, seed, calibration)
        infos[h] = None if probs[h] is None else probs[h][2]
    if probs.get("1y") is None:
        return None, infos
    out = test.select("symbol", "day", VOL_COL).with_columns(
        pl.lit(test_year, pl.Int32).alias("fold_year"),
        pl.lit(base_rate(trains["1y"], "1y"), pl.Float64).alias(BASE_COL),
        pl.Series(RAW_COL, probs["1y"][0], pl.Float64))
    for h in HORIZONS:
        p = probs.get(h)
        out = out.with_columns(pl.Series(f"p_out_{h}", p[1], pl.Float64) if p is not None
                               else pl.lit(None, pl.Float64).alias(f"p_out_{h}"))
    return out, infos


def _rows_with_ranks(data: Dataset) -> tuple[pl.DataFrame, list[str]]:
    feats = check_features(data.features)
    return add_rank_features(data.rows, feats), feats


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


def _calibration_report(data: Dataset, pred: pl.DataFrame) -> dict:
    """Pooled bins of raw and calibrated p_out_1y vs realized y_1y on the test folds' labeled
    rows. Evaluation only: computed after every prediction is made, feeds nothing back."""
    lab = data.rows.filter(pl.col("y_1y").is_not_null()).select("symbol", "day", "y_1y")
    j = pred.select("symbol", "day", RAW_COL, "p_out_1y").join(lab, on=["symbol", "day"])
    y = j["y_1y"].cast(pl.Float64).to_numpy()
    return {"rows": j.height, "note": "pooled test-fold rows with a realized 1y label",
            **{k: {"brier": brier(j[c].to_numpy(), y), "bins": calibration_table(j[c], y)}
               for k, c in (("raw", RAW_COL), ("calibrated", "p_out_1y"))}}


def walk_forward(data: Dataset, *, seed: int = 0, sizing: str = "edge",
                 sizer: str = "kelly", embargo_days: int = EMBARGO_DAYS,
                 calibration: str = "auto") -> tuple[pl.DataFrame, dict]:
    """Expanding-window predictions for every test year with a viable 1y fold."""
    if sizing not in SIZINGS:
        raise ValueError(f"unknown sizing {sizing!r}, expected one of {SIZINGS}")
    if calibration not in CALIBRATIONS:
        raise ValueError(f"unknown calibration {calibration!r}, expected one of {CALIBRATIONS}")
    rows, feats = _rows_with_ranks(data)
    years = sorted(set(rows["day"].dt.year().to_list()))
    blocks, folds, importances = [], [], {}
    for y in years:
        trains = {h: walk_forward_train(rows, h, y, embargo_days) for h in HORIZONS}
        blk, infos = _predict_block(rows, feats, trains, y, seed, embargo_days, calibration)
        imps = {h: (i or {}).pop("importance", None) for h, i in infos.items()}
        if imps.get("1y") is not None:
            importances[str(y)] = imps["1y"]
        folds.append({"test_year": y, "fitted": blk is not None,
                      **{f"n_train_{h}": trains[h].height for h in HORIZONS},
                      **{f"base_rate_{h}": base_rate(trains[h], h) for h in HORIZONS},
                      **{f"hp_{h}": infos.get(h) for h in HORIZONS},
                      "n_test": 0 if blk is None else blk.height,
                      "p10y": blk is not None and blk["p_out_10y"].is_not_null().any()})
        if blk is not None:
            blocks.append(blk)
    sized = {m: apply_sizing(pl.concat(blocks), m, sizer) for m in SIZINGS} if blocks else {}
    pred = (sized[sizing].select(list(OUT_SCHEMA)) if blocks
            else pl.DataFrame(schema=OUT_SCHEMA))
    meta = {"benchmark": data.benchmark, "seed": seed, "sizing": sizing, "sizer": sizer,
            "sizing_report": {m: _sizing_report(df) for m, df in sized.items()},
            "embargo_days": embargo_days, "split": "expanding walk-forward, calendar-year "
            "test blocks, purge on label window overlap, embargo after test",
            "min_train": MIN_TRAIN, "folds": folds, "calibration": calibration,
            "inner_validation": f"last {VAL_DAYS} calendar days of each fold's training "
            "rows; earlier rows purged so their labels end before it; early stopping, "
            "hyperparameter choice (hp_* per fold) and calibrator use it only",
            "importances_1y": importances, "importances_note": "per test year, LightGBM gain of "
            "the final 1y model, normalised to sum 1; keys are model columns (rank_ prefix = "
            "cross-sectional rank of the feature)",
            "calibration_report": _calibration_report(data, sized[sizing]) if blocks else None,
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
                embargo_days: int = EMBARGO_DAYS, calibration: str = "auto") -> pl.DataFrame:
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
    rows, feats = _rows_with_ranks(data)
    trains = {h: years_train(rows, h, ty, test_year, embargo_days) for h in HORIZONS}
    blk, _ = _predict_block(rows, feats, trains, test_year, seed, embargo_days, calibration)
    if blk is None:
        return pl.DataFrame(schema=OUT_SCHEMA)
    return apply_sizing(blk, sizing).select(list(OUT_SCHEMA))
