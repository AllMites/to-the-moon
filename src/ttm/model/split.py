"""Walk-forward splits by calendar year with purge and embargo, plus a leak validator.

Test block = one calendar year [Jan 1, Dec 31]. A training row with decision day d and label
window [d, label_end] is
- purged when that window overlaps the test block (its label would use test-period prices);
- embargoed when d falls in (test end, test end + embargo_days]: its features look back into
  the test block. Default embargo = the feature lookback (420 calendar days).
Expanding walk-forward trains on rows before the test block only, so after purging every
training label ended before the test block began. `fit_predict` allows train years after
the test year (hold-out year); purge and embargo then do real work on both sides.
`validate_split` is called on every split before fitting.
"""
from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from ttm.features.build import LOOKBACK_DAYS

EMBARGO_DAYS = LOOKBACK_DAYS


class LeakError(AssertionError):
    pass


def year_block(year: int) -> tuple[date, date]:
    return date(year, 1, 1), date(year, 12, 31)


def _leaky(train: pl.DataFrame, label_end: str, start: date, end: date,
           embargo_days: int) -> pl.Expr:
    d, le = pl.col("day"), pl.col(label_end)
    overlap = (d <= end) & (le.is_null() | (le >= start))
    embargo = (d > end) & (d <= end + timedelta(days=embargo_days))
    return overlap | embargo


def purge(train: pl.DataFrame, label_end: str, start: date, end: date,
          embargo_days: int = EMBARGO_DAYS) -> pl.DataFrame:
    """Drop training rows that overlap the test block [start, end] or sit in its embargo."""
    return train.filter(~_leaky(train, label_end, start, end, embargo_days))


def validate_split(train: pl.DataFrame, label_end: str, start: date, end: date,
                   embargo_days: int = EMBARGO_DAYS) -> None:
    """Raise LeakError if any training row's label window overlaps [start, end] or the row
    falls in the embargo after `end`. Rows need `day` and `label_end`."""
    n = train.filter(_leaky(train, label_end, start, end, embargo_days)).height
    if n:
        raise LeakError(f"{n} of {train.height} training rows leak into test block "
                        f"{start}..{end} (label_end={label_end}, embargo={embargo_days}d)")


def walk_forward_train(rows: pl.DataFrame, horizon: str, test_year: int,
                       embargo_days: int = EMBARGO_DAYS) -> pl.DataFrame:
    """Expanding-window, purged training rows for one test year and horizon."""
    start, end = year_block(test_year)
    tr = rows.filter(pl.col("is_train") & pl.col(f"label_{horizon}").is_not_null()
                     & (pl.col("day") < start))
    return purge(tr, f"label_end_{horizon}", start, end, embargo_days)


def years_train(rows: pl.DataFrame, horizon: str, train_years: list[int], test_year: int,
                embargo_days: int = EMBARGO_DAYS) -> pl.DataFrame:
    """Training rows from arbitrary `train_years` (may follow the test year), purged."""
    if test_year in train_years:
        raise LeakError(f"test year {test_year} is also a train year")
    start, end = year_block(test_year)
    tr = rows.filter(pl.col("is_train") & pl.col(f"label_{horizon}").is_not_null()
                     & pl.col("day").dt.year().is_in(list(train_years)))
    return purge(tr, f"label_end_{horizon}", start, end, embargo_days)
