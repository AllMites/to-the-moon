"""Inner validation slice, cross-sectional rank features, post-hoc calibration, calibration bins.

INNER VALIDATION: inside one fold's (already purged) training rows, the slice of rows whose
decision day falls in the last VAL_DAYS calendar days of the training window is the inner
validation slice. The rest is purged against it exactly like a training set against a test
block (ttm.model.split.purge): an inner-fit row survives only if its label window ended
before the slice began. Early stopping, hyperparameter choice and the calibrator all use this
slice only; the test fold's labels never enter any of them.

RANK FEATURES: per-symbol market features (ttm.features.build.MARKET) ranked within each day
across the symbols listed that day, scaled to (0, 1). A day's rank uses only that day's
features, so it adds no lookahead. Macro and news features are market-wide (one value per
day), so they have no cross-section and are not ranked.

CALIBRATION: none, Platt or isotonic, fitted on the inner model's out-of-sample predictions on
the inner validation slice, applied to the test fold's raw predictions. `auto` (default)
picks the method per fold inside the slice (select_calibrator): on real data a fixed
isotonic map made pooled Brier worse (see docs/model-calibration.md).
Calibrated p is clipped to [P_CLIP, 1 - P_CLIP] so a sparse extreme bin cannot claim
certainty.

Binning copies ttm.grader.grade._calibration: CALIBRATION_BINS equal-width bins on [0, 1],
bin_lo inclusive, p = 1 in the top bin.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ttm.features.build import MARKET
from ttm.model.split import EMBARGO_DAYS, purge, validate_split

VAL_DAYS = 365
CALIBRATIONS = ("auto", "isotonic", "platt", "none")
CALIBRATION_BINS = 10
P_CLIP = 0.01
RANK_PREFIX = "xr_"


def rank_cols(feats: list[str]) -> list[str]:
    return [RANK_PREFIX + f for f in feats if f in MARKET]


def add_rank_features(rows: pl.DataFrame, feats: list[str]) -> pl.DataFrame:
    """Add RANK_PREFIX + f for each per-symbol feature f: (rank - 0.5) / n within the day,
    over non-null values; null stays null."""
    exprs = []
    for f in feats:
        if f not in MARKET:
            continue
        c = pl.col(f)
        exprs.append(((c.rank("average").over("day") - 0.5) / c.count().over("day"))
                     .alias(RANK_PREFIX + f))
    return rows.with_columns(exprs) if exprs else rows


def inner_split(train: pl.DataFrame, horizon: str, val_days: int = VAL_DAYS,
                embargo_days: int = EMBARGO_DAYS) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(inner_fit, inner_val). inner_val = rows with day in the last `val_days` calendar days
    of `train`; inner_fit = earlier rows, purged so every label window ends before inner_val
    starts. Validated with the same leak check as the outer split."""
    if train.height == 0:
        return train, train
    last = train["day"].max()
    vs = last - timedelta(days=val_days - 1)
    le = f"label_end_{horizon}"
    val = train.filter(pl.col("day") >= vs)
    fit = purge(train.filter(pl.col("day") < vs), le, vs, last, embargo_days)
    validate_split(fit, le, vs, last, embargo_days)
    return fit, val


def fit_calibrator(p: np.ndarray, y: np.ndarray, method: str
                   ) -> Callable[[np.ndarray], np.ndarray] | None:
    """Map raw p -> calibrated p, learned from (p, y) on the inner validation slice only."""
    if method not in CALIBRATIONS or method == "auto":
        raise ValueError(f"unknown calibration {method!r}, expected one of {CALIBRATIONS}")
    if method == "none" or len(np.unique(y)) < 2:
        return None
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return lambda q: np.clip(iso.predict(q), P_CLIP, 1 - P_CLIP)
    lo = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    lr = LogisticRegression(C=1e6).fit(lo.reshape(-1, 1), y)

    def platt(q: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(q, 1e-6, 1 - 1e-6) / np.clip(1 - q, 1e-6, 1))
        return np.clip(lr.predict_proba(z.reshape(-1, 1))[:, 1], P_CLIP, 1 - P_CLIP)
    return platt


def select_calibrator(p: np.ndarray, y: np.ndarray, day: np.ndarray, method: str = "auto"
                      ) -> tuple[Callable[[np.ndarray], np.ndarray] | None, str, dict]:
    """`auto`: choose among none / platt / isotonic inside the inner validation slice only.
    Each is fitted on the slice's earlier half (by day) and scored by Brier on the later half;
    the lowest wins (ties: simpler first), then is refitted on the whole slice. Any other
    `method` is used as given. Returns (calibrator or None, method used, half-slice scores)."""
    if method != "auto":
        cal = fit_calibrator(p, y, method)
        return cal, method if cal is not None else "none", {}
    cut = np.sort(day)[len(day) // 2]
    a, b = day < cut, day >= cut
    scores = {}
    if a.sum() and b.sum() and len(np.unique(y[a])) == 2:
        for m in ("none", "platt", "isotonic"):
            cal = fit_calibrator(p[a], y[a], m)
            q = p[b] if cal is None else cal(p[b])
            scores[m] = brier(q, y[b])
    best = min(scores, key=scores.get) if scores else "none"
    cal = fit_calibrator(p, y, best)
    return cal, best if cal is not None else "none", scores


def calibration_table(p: pl.Series | np.ndarray, y: pl.Series | np.ndarray) -> list[dict]:
    """Equal-width bins as in the grader: bin_lo, bin_hi, n, mean_p, outperform_rate."""
    df = pl.DataFrame({"p": pl.Series(p, dtype=pl.Float64),
                       "y": pl.Series(y).cast(pl.Float64)}).drop_nulls()
    df = df.with_columns((pl.col("p") * CALIBRATION_BINS).floor()
                         .clip(0, CALIBRATION_BINS - 1).cast(pl.Int32).alias("_b"))
    t = (df.group_by("_b").agg(pl.len().alias("n"), pl.col("p").mean().alias("mean_p"),
                               pl.col("y").mean().alias("outperform_rate"))
         .sort("_b").with_columns((pl.col("_b") / CALIBRATION_BINS).round(9).alias("bin_lo"),
                                  ((pl.col("_b") + 1) / CALIBRATION_BINS).round(9)
                                  .alias("bin_hi")))
    return t.select("bin_lo", "bin_hi", "n", "mean_p", "outperform_rate").to_dicts()


def brier(p: np.ndarray, y: np.ndarray) -> float | None:
    return float(np.mean((p - y) ** 2)) if len(p) else None
