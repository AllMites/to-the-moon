"""Training and prediction rows: one per (symbol, trading day) market state.

Rows are market states, never archetype decisions. The model sees only `ttm.features.FEATURES`;
archetype ids or parameters would let it learn the generator (feasibility doc section 10), so
`check_features` rejects them.

Targets: fee-free excess return of the symbol vs the benchmark over 1y and 10y, from
`ttm.labels.label_pairs` with `FeeModel.zero()`. y_h = label_h > 0 (outperform). Each row
also carries `label_end_h` = entry day + h years, the last day its label can depend on; the
split code purges on it. Labels are computed only for training-stride rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from ttm.contracts import Bar
from ttm.engine import FeeModel
from ttm.features import FEATURES, feature_table
from ttm.labels import HORIZONS, INDEX_SYMBOLS, LabelConfig, label_pairs
from ttm.labels.outcome import add_years

FORBIDDEN = ("archetype", "param", "run_id", "policy")


def check_features(cols: list[str]) -> list[str]:
    """Circularity guard: model inputs must be market-state features only."""
    bad = [c for c in cols if c not in FEATURES or any(f in c.lower() for f in FORBIDDEN)]
    if bad:
        raise ValueError(f"non market-state feature columns: {bad}")
    return list(cols)


@dataclass(frozen=True)
class Dataset:
    """`rows`: symbol, day, FEATURES, is_train, and for each horizon h (training rows only)
    label_h, y_h (bool), label_end_h. `benchmark` names the label benchmark."""
    rows: pl.DataFrame
    benchmark: str

    @property
    def features(self) -> list[str]:
        return check_features([c for c in self.rows.columns if c in FEATURES])


def _days(bars: dict[str, list[Bar]], start: date | None, end: date | None) -> list[date]:
    days = sorted({b.day for v in bars.values() for b in v})
    return [d for d in days if (start is None or d >= start) and (end is None or d <= end)]


def build_dataset(bars: dict[str, list[Bar]], root: Path | str, *,
                  news: pl.DataFrame | None = None, train_every: int = 5,
                  predict_every: int = 1, start: date | None = None,
                  end: date | None = None) -> Dataset:
    """Rows for every `predict_every`-th trading day where the symbol has a bar (index
    symbols excluded). Every `train_every`-th of those calendar days is a training row and
    gets labels; the stride thins overlapping, autocorrelated label windows."""
    if train_every % predict_every:
        raise ValueError("train_every must be a multiple of predict_every")
    cal = _days(bars, start, end)
    pred_days = cal[::predict_every]
    train_days = set(cal[::train_every])
    symbols = sorted(s for s, v in bars.items() if v and s not in INDEX_SYMBOLS)
    have = {(s, b.day) for s in symbols for b in bars[s]}
    feats = feature_table(symbols, pred_days, root=root, news=news)
    feats = feats.filter(pl.Series([(s, d) in have for s, d in
                                    zip(feats["symbol"], feats["day"], strict=True)]))
    feats = feats.with_columns(pl.col("day").is_in(sorted(train_days)).alias("is_train"))
    tr = feats.filter(pl.col("is_train"))
    lab = label_pairs(zip(tr["symbol"], tr["day"], strict=True), bars, FeeModel.zero(),
                      LabelConfig())
    bench = lab["benchmark"][0] if lab.height else "none"
    keep = ["symbol", "day"]
    for h, years in HORIZONS.items():
        lab = lab.with_columns(
            (pl.col(f"label_{h}") > 0).alias(f"y_{h}"),
            pl.col("entry_day").map_elements(lambda d, y=years: add_years(d, y),
                                             return_dtype=pl.Date).alias(f"label_end_{h}"))
        keep += [f"label_{h}", f"y_{h}", f"label_end_{h}"]
    rows = feats.join(lab.select(keep), on=["symbol", "day"], how="left")
    return Dataset(rows.sort(["symbol", "day"]), bench)
