"""python -m ttm.model [--fixture|--real] --out data/predictions.parquet

Writes columns symbol, day, fold_year, p_out_1y, p_out_10y (null if no 10y fold),
model_weight, model_action ('buy'|'sell'|'hold'), plus <out>.meta.json with per-fold training
counts and training base rates. --fixture builds the synthetic dataset in a temp dir; --real reads the store.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import polars as pl

from ttm.data import fixtures
from ttm.model.calibrate import CALIBRATIONS
from ttm.model.dataset import build_dataset
from ttm.model.split import EMBARGO_DAYS
from ttm.model.train import load_store, walk_forward


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ttm.model", description=__doc__)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--fixture", action="store_true", help="synthetic data (default)")
    src.add_argument("--real", action="store_true", help="real store under --root")
    ap.add_argument("--root", default=None, help="data root for --real (default data/)")
    ap.add_argument("--out", default="data/predictions.parquet")
    ap.add_argument("--news", default=None, help="news parquet for news features")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizing", choices=["edge", "rank"], default="edge",
                    help="edge: size on p minus the fold's training base rate (default); "
                         "rank: top-q of p per day")
    ap.add_argument("--sizer", choices=["kelly", "vol"], default="kelly",
                    help="weight rule on edge for --sizing edge")
    ap.add_argument("--train-every", type=int, default=5, help="trading days between train rows")
    ap.add_argument("--predict-every", type=int, default=1)
    ap.add_argument("--embargo-days", type=int, default=EMBARGO_DAYS)
    ap.add_argument("--calibration", choices=list(CALIBRATIONS), default="isotonic",
                    help="post-hoc calibrator fitted on each fold's inner validation slice")
    a = ap.parse_args(argv)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        root = (Path(a.root) if a.root else None) if a.real else fixtures.build(
            Path(tmp) / "fixture")
        bars, r = load_store(root)
        if not bars:
            print(f"no bars under {r}", file=sys.stderr)
            return 1
        news = pl.read_parquet(a.news) if a.news else None
        data = build_dataset(bars, r, news=news, train_every=a.train_every,
                             predict_every=a.predict_every)
        pred, meta = walk_forward(data, seed=a.seed, sizing=a.sizing, sizer=a.sizer,
                                  embargo_days=a.embargo_days, calibration=a.calibration)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out)
    meta["source"] = "real" if a.real else "fixture"
    out.with_name(out.stem + ".meta.json").write_text(json.dumps(meta, indent=2, default=str))
    fitted = [f["test_year"] for f in meta["folds"] if f["fitted"]]
    n10 = sum(f["p10y"] for f in meta["folds"])
    print(f"{len(fitted)} folds {fitted[:1]}..{fitted[-1:]}, 10y folds {n10}, "
          f"{pred.height} rows, {time.perf_counter() - t0:.1f}s -> {out}")
    bases = [f["base_rate_1y"] for f in meta["folds"] if f["fitted"]]
    if bases:
        print(f"1y training base rate {min(bases):.3f}..{max(bases):.3f}")
    for m, r in meta["sizing_report"].items():
        print(f"sizing {m}{' (written)' if m == a.sizing else ''}: buy {r['share_buy']:.1%} "
              f"sell {r['share_sell']:.1%} hold {r['share_hold']:.1%}")
    rep = meta["calibration_report"]
    if rep:
        for k in ("raw", "calibrated"):
            bins = " ".join(f"{b['bin_lo']:.1f}:{b['outperform_rate']:.2f}/{b['n']}"
                            for b in rep[k]["bins"])
            print(f"calibration {k} (brier {rep[k]['brier']:.4f}): {bins}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
