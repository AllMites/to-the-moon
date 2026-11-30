"""python -m ttm.grader --runs data/runs.parquet --preds data/predictions.parquet --out data/grades/

Writes one parquet per table (agreement, return_gap, by_regime, luck_skill, calibration,
exclusions). Grades 1y only unless --horizons 1y,10y (10y prints a warning, decision 20).
--macro points at a store macro.parquet; its VIX series adds the VIX-tercile regime split.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from ttm.grader.grade import DEFAULT_HORIZONS, MAX_JOIN_LOSS, WARN_10Y, JoinLossError, grade


def vix_regimes(macro: pl.DataFrame) -> pl.DataFrame:
    """day, vix from a store macro frame (latest vintage per period)."""
    return (macro.filter(pl.col("series") == "VIX").sort("period", "as_of")
            .unique("period", keep="last").sort("period")
            .select(pl.col("period").alias("day"), pl.col("value").alias("vix")))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ttm.grader", description=__doc__)
    ap.add_argument("--runs", default="data/runs.parquet")
    ap.add_argument("--preds", default="data/predictions.parquet")
    ap.add_argument("--out", default="data/grades/")
    ap.add_argument("--macro", default=None, help="macro.parquet for the VIX regime split")
    ap.add_argument("--max-join-loss", type=float, default=MAX_JOIN_LOSS)
    ap.add_argument("--horizons", default=",".join(DEFAULT_HORIZONS),
                    help="comma list from 1y,10y (default 1y)")
    a = ap.parse_args(argv)
    horizons = tuple(h.strip() for h in a.horizons.split(",") if h.strip())
    if "10y" in horizons:
        print(WARN_10Y, file=sys.stderr)

    regimes = vix_regimes(pl.read_parquet(a.macro)) if a.macro else None
    try:
        tables = grade(pl.read_parquet(a.runs), pl.read_parquet(a.preds), regimes,
                       a.max_join_loss, horizons)
    except (JoinLossError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.write_parquet(out / f"{name}.parquet")
    with pl.Config(tbl_rows=50, tbl_cols=20):
        print(tables["agreement"])
        print(tables["exclusions"])
        print(tables["calibration"].filter(pl.col("fold_year").is_null()))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
