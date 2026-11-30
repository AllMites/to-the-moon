"""python -m ttm.eval --grades data/grades --runs data/runs_predyears.parquet \
        --preds data/predictions.parquet --out paper/figures

Writes every figure (SVG and PNG) and table (CSV) listed in paper/figures/README.md to --out and
paper/numbers.json (one entry per {{placeholder}} in paper/paper.md). --fixture uses small
synthetic inputs instead of files. --check-placeholders only checks that numbers.json covers
every placeholder (exit 1 if not). Intervals: 95% block bootstrap, blocks = decision year.

News ablation: add `--ablation-grades data/grades_price` (price-only baseline; its predictions
are read from predictions_price.parquet next to --preds, or --ablation-preds). Paired block
bootstrap of the news minus price-only difference in Brier, AUC, ECE and mean return gap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

from ttm.eval import figures, tables
from ttm.eval.ablation import ablate
from ttm.eval.analysis import analyse
from ttm.eval.fixture import make_fixture
from ttm.eval.numbers import build_numbers, check_placeholders, write_numbers
from ttm.eval.rows import graded_rows
from ttm.eval.stats import N_RESAMPLES, SEED
from ttm.grader.__main__ import vix_regimes
from ttm.grader.grade import base_rates_from_meta


def _read(p: Path) -> pl.DataFrame | None:
    return pl.read_parquet(p) if p.exists() else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ttm.eval", description=__doc__)
    ap.add_argument("--grades", default="data/grades")
    ap.add_argument("--runs", default="data/runs_predyears.parquet")
    ap.add_argument("--preds", default="data/predictions.parquet")
    ap.add_argument("--ablation-grades", default=None, help="grader output of the price-only "
                    "baseline (e.g. data/grades_price); turns the news ablation on")
    ap.add_argument("--ablation-preds", default=None, help="price-only predictions parquet "
                    "(default: predictions_price.parquet next to --preds)")
    ap.add_argument("--data", default=None, help="store dir with bars/macro/news parquet "
                    "(default: the folder of --preds)")
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--paper", default="paper/paper.md")
    ap.add_argument("--numbers", default=None, help="default: <out>/../numbers.json")
    ap.add_argument("--fixture", action="store_true", help="synthetic inputs, no files read")
    ap.add_argument("--check-placeholders", action="store_true")
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    out = Path(a.out)
    numbers_path = Path(a.numbers) if a.numbers else out.parent / "numbers.json"

    if a.check_placeholders:
        bad = check_placeholders(Path(a.paper), numbers_path)
        for b in bad:
            print(b, file=sys.stderr)
        print("placeholders: ok" if not bad else f"placeholders: {len(bad)} problem(s)")
        return 1 if bad else 0

    data_dir = None
    price_preds, price_meta = None, {}
    if a.fixture:
        fx = make_fixture(a.seed)
        runs, preds, macro, bars, meta = (fx["runs"], fx["preds"], fx["macro"], fx["bars"],
                                          fx["meta"])
        price_preds, price_meta = fx["preds_price"], fx["meta_price"]
    else:
        preds_path = Path(a.preds)
        data_dir = Path(a.data) if a.data else preds_path.parent
        runs, preds = pl.read_parquet(a.runs), pl.read_parquet(preds_path)
        macro, bars = _read(data_dir / "macro.parquet"), _read(data_dir / "bars.parquet")
        mp = preds_path.with_name(preds_path.stem + ".meta.json")
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        if a.ablation_grades or a.ablation_preds:
            pp = Path(a.ablation_preds) if a.ablation_preds else                 preds_path.with_name("predictions_price.parquet")
            price_preds = pl.read_parquet(pp)
            pm = pp.with_name(pp.stem + ".meta.json")
            price_meta = json.loads(pm.read_text()) if pm.exists() else {}
        if not meta:
            print("warning: no predictions.meta.json; base rates fall back to 0.5",
                  file=sys.stderr)
    base = base_rates_from_meta(meta)["1y"] if meta else {}
    regimes = vix_regimes(macro) if macro is not None and macro.height else None
    rows = graded_rows(runs, preds, regimes, base)
    if not a.fixture:
        ag = _read(Path(a.grades) / "agreement.parquet")
        if ag is not None:
            n_g = ag.filter((pl.col("archetype") == "ALL") & (pl.col("horizon") == "1y"))["n"]
            if n_g.len() and int(n_g[0]) != rows.height:
                print(f"warning: grader agreement N={int(n_g[0]):,} but rebuilt "
                      f"{rows.height:,} graded rows; check that --runs matches the grades",
                      file=sys.stderr)
    res = analyse(rows, n_resamples=a.resamples, seed=a.seed)
    abl = None
    if price_preds is not None:
        pbase = base_rates_from_meta(price_meta)["1y"] if price_meta else {}
        rows_p = graded_rows(runs, price_preds, regimes, pbase)
        abl = ablate(rows_p, rows, n_resamples=a.resamples, seed=a.seed)
    fi = figures.feature_importance(meta)
    news = _read(data_dir / "news.parquet") if data_dir else None

    out.mkdir(parents=True, exist_ok=True)
    figures.all_figures(res, out, abl, fi)
    t = {
        "tab01_data_sources": tables.tab01_data_sources(bars, macro),
        "tab02_archetype_params": tables.tab02_archetype_params(),
        "tab03_fee_model": tables.tab03_fee_model(),
        "tab04_decision_counts": tables.tab04_decision_counts(runs),
        "tab05_main_results": tables.tab05_main_results(res, abl),
        "tab06_robustness": tables.tab06_robustness(res),
        "tab07_real_proxy_check": tables.tab07_real_proxy(),
    }
    if abl is not None:
        t["tab08_news_ablation"] = tables.tab08_news_ablation(abl)
    for name, df in t.items():
        tables.write_csv(df, out / f"{name}.csv")
    write_numbers(build_numbers(res, runs, bars, macro, data_dir, abl=abl, fi=fi, news=news), numbers_path)
    print(f"graded decisions N={res.n_rows:,}; symbol-days N={res.n_outcomes:,}; "
          f"decision years {len(res.years)}")
    print(f"-> {out} ({len(list(out.glob('fig*')))} figure files, {len(t)} tables), "
          f"{numbers_path}")
    if Path(a.paper).exists():
        bad = check_placeholders(Path(a.paper), numbers_path)
        for b in bad:
            print(b, file=sys.stderr)
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
