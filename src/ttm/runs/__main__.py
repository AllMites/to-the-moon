"""python -m ttm.runs [--fixture|--real] --out data/runs.parquet

--fixture builds the synthetic dataset in a temp dir; --real reads the store (TTM_DATA_DIR or
data/). Both also write <out>.warnings.parquet and <out>.summary.json (executed share by
archetype, null-label shares by horizon, counts). Real prices start 2009-08, so label_10y is null for decisions after about 2015-2016.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import polars as pl

from ttm.data import fixtures, store
from ttm.engine import load_fees
from ttm.labels import LabelConfig, drop_invalid_bars
from ttm.news import load_news
from ttm.runs.runner import (
    DEFAULT_ARCHETYPES,
    DEFAULT_CASH,
    default_specs,
    load_raw,
    run_grid,
    run_warnings,
)


def thin_params(specs: list, k: int) -> list:
    """Keep k evenly spaced param sets (grid order) per archetype; run ids are kept."""
    pids: dict[str, list[str]] = {}
    for sp in specs:
        if sp.params_id not in pids.setdefault(sp.archetype, []):
            pids[sp.archetype].append(sp.params_id)
    keep = set()
    for arch, ps in pids.items():
        n = min(k, len(ps))
        keep |= {(arch, ps[round(i * (len(ps) - 1) / max(n - 1, 1))]) for i in range(n)}
    return [sp for sp in specs if (sp.archetype, sp.params_id) in keep]


def _share(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def run_summary(table: pl.DataFrame) -> dict:
    """Numbers for the paper: executed share by archetype, null-label shares by horizon, counts.

    null_label_share: share of decisions with a null label, over all decisions and over the
    executed ones (skipped orders are always unlabeled, so the executed view is the honest one).
    """
    def block(t: pl.DataFrame) -> dict:
        ex = t.filter(pl.col("executed"))
        return {
            "n_decisions": t.height, "n_executed": ex.height,
            "executed_share": _share(ex.height, t.height),
            "null_label_share": {h: {
                "all": _share(int(t[f"label_{h}"].is_null().sum()), t.height),
                "executed": _share(int(ex[f"label_{h}"].is_null().sum()), ex.height)}
                for h in ("1y", "10y")},
        }
    by = {a: block(table.filter(pl.col("archetype") == a))
          for a in sorted(table["archetype"].unique().to_list())}
    return {**block(table),
            "n_runs": table["run_id"].n_unique(), "n_symbols": table["symbol"].n_unique(),
            "by_archetype": by,
            "executed_share_by_archetype": {a: b["executed_share"] for a, b in by.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ttm.runs", description=__doc__)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--fixture", action="store_true", help="synthetic data (default)")
    src.add_argument("--real", action="store_true", help="real store under --root")
    ap.add_argument("--root", default=None, help="data root for --real (default data/)")
    ap.add_argument("--out", default="data/runs.parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--every-months", type=int, default=3, help="months between start dates")
    ap.add_argument("--archetypes", default=",".join(DEFAULT_ARCHETYPES))
    ap.add_argument("--benchmark", default="auto", help='"auto", "EW" or an index symbol')
    ap.add_argument("--fees", default=None, help="fees toml (default config/fees.toml)")
    ap.add_argument("--cash", type=float, default=DEFAULT_CASH)
    ap.add_argument("--limit", type=int, default=None, help="only the first N runs")
    ap.add_argument("--params-per-archetype", type=int, default=None,
                    help="keep K evenly spaced param sets of each archetype grid")
    ap.add_argument("--news", default=None,
                    help="news parquet (ttm.news.SCHEMA) for the news archetype; --real "
                         "default <root>/news.parquet, --fixture uses the bundled fixture")
    a = ap.parse_args(argv)

    t0 = time.perf_counter()
    archetypes = tuple(a.archetypes.split(","))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(a.root) if a.real and a.root else (
            store.default_root() if a.real else fixtures.build(Path(tmp) / "fixture"))
        bars, invalid = drop_invalid_bars(load_raw(root))
        bars = {s: b for s, b in bars.items() if b}
        if not bars:
            print(f"no bars under {root}", file=sys.stderr)
            return 1
        news = None
        if "news" in archetypes:
            npath = Path(a.news) if a.news else (root / "news.parquet" if a.real else None)
            if npath is not None and not npath.exists():
                print(f"news archetype needs news: {npath} not found (pass --news, or drop "
                      "'news' from --archetypes)", file=sys.stderr)
                return 1
            news = (pl.read_parquet(npath) if npath is not None else
                    load_news(datetime(1900, 1, 1), datetime(2100, 1, 1),
                              datetime(2100, 1, 1), source="fixture"))
        specs = default_specs(bars, archetypes, a.seed, a.every_months)
        if a.params_per_archetype is not None:
            specs = thin_params(specs, a.params_per_archetype)
        if a.limit is not None:
            specs = specs[: a.limit]
        cfg = LabelConfig(benchmark=a.benchmark)
        table = run_grid(bars, specs, load_fees(a.fees), a.cash, a.workers, root, cfg, news)
        warns = pl.concat([run_warnings(bars, cfg), invalid])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    warns.write_parquet(out.with_name(out.stem + ".warnings.parquet"))
    out.with_name(out.stem + ".summary.json").write_text(
        json.dumps(run_summary(table), indent=2) + "\n")
    for r in warns.iter_rows(named=True):
        print(f"warning: {r['detail']}", file=sys.stderr)
    n10 = table["label_10y"].is_not_null().sum()
    n1 = table["label_1y"].is_not_null().sum()
    print(f"{len(specs)} runs, {table.height} decisions, label_1y {n1}, label_10y {n10}, "
          f"benchmark {table['benchmark'][0] if table.height else '-'}, "
          f"{time.perf_counter() - t0:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
