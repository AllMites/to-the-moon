"""CSV tables tab01..tab07 (names and contents per paper/figures/README.md)."""
from __future__ import annotations

import tomllib
from pathlib import Path

import polars as pl

from ttm.eval.ablation import Ablation
from ttm.eval.analysis import Results

REPO = Path(__file__).resolve().parents[3]
STAT_COLS = ["scope", "group", "metric", "n", "n_blocks", "estimate", "ci_lo", "ci_hi"]

MACRO_META = {  # name -> (frequency, license, point-in-time)
    "BSP_RATE": ("daily", "BIS: free reuse with attribution", "as_of per row"),
    "PH_CPI": ("monthly", "BIS: free reuse with attribution",
               "latest vintage only (revisions leak slightly)"),
    "PHP_USD": ("daily", "BIS: free reuse with attribution", "as_of per row"),
    "VIX": ("daily", "FRED public CSV, cite CBOE", "as_of per row"),
    "OIL_BRENT": ("daily", "FRED public CSV, cite EIA", "as_of per row"),
    "SP500": ("daily", "Yahoo terms: personal use", "as_of per row"),
}
ARCH_SOURCE = {
    "momentum": "Jegadeesh and Titman (1993)",
    "disposition": "Odean (1998); Shefrin and Statman (1985)",
    "dca": "Constantinides (1979); Statman (1995)",
    "buyhold": "Barber and Odean (2000); Benartzi and Thaler (2001)",
    "news": "Tetlock (2007); Barber and Odean (2008)",
}


def tab01_data_sources(bars: pl.DataFrame | None, macro: pl.DataFrame | None) -> pl.DataFrame:
    cols = ["name", "series", "start", "end", "frequency", "license", "point_in_time"]
    rows = []
    if bars is not None and bars.height:
        rows.append(("PSE EDGE", "daily OHLC and traded value", str(bars["day"].min()),
                     str(bars["day"].max()), "daily",
                     "personal, non-commercial; confirm with PSE; do not redistribute",
                     "latest revision by as_of (decision 14); active names only (decision 9)"))
    if macro is not None and macro.height:
        for s in sorted(macro["series"].unique().to_list()):
            m = macro.filter(pl.col("series") == s)
            f, lic, pit = MACRO_META.get(s, ("", "", ""))
            rows.append((f"{m['source'][0]} {s}", s, str(m["period"].min()),
                         str(m["period"].max()), f, lic, pit))
    rows.append(("GDELT 2 news tone", "news_tone, news_n", "2015-02-19", "", "daily",
                 "see docs/news-coverage.md",
                 ("article enters on or after its timestamp (decision 17); "
                  "not in the data store of this run")))
    return pl.DataFrame(rows, schema=cols, orient="row")


def tab02_archetype_params() -> pl.DataFrame:
    from ttm.archetypes import ARCHETYPES

    rows = []
    for name, (pcls, _) in ARCHETYPES.items():
        grid = pcls.grid()
        for f in pcls.__dataclass_fields__:
            vals = sorted({getattr(p, f) for p in grid if getattr(p, f) is not None},
                          key=lambda v: (str(type(v)), v))
            if len(vals) > 1:
                rows.append((name, f, " ".join(str(v) for v in vals), len(grid),
                             ARCH_SOURCE.get(name, "")))
    return pl.DataFrame(rows, schema=["archetype", "parameter", "values_swept", "grid_size",
                                      "literature_source"], orient="row")


def tab03_fee_model(path: Path | None = None) -> pl.DataFrame:
    p = path or REPO / "config" / "fees.toml"
    cols = ["item", "value", "unit", "source"]
    if not p.exists():
        return pl.DataFrame(schema={c: pl.Utf8 for c in cols})
    cfg = tomllib.loads(p.read_text(encoding="utf-8"))
    rows = []
    for sec, items in cfg.items():
        for k, v in items.items():
            unit = "fraction of gross" if k.endswith("rate") else "PHP"
            rows.append((f"{sec}.{k}", str(v), unit,
                         "config/fees.toml; placeholder pending PSE confirmation (HUMAN task 1)"))
    return pl.DataFrame(rows, schema=cols, orient="row")


def tab04_decision_counts(runs: pl.DataFrame) -> pl.DataFrame:
    """Executed decisions per archetype, decision year and 1y label class."""
    return (runs.filter(pl.col("executed"))
            .with_columns(
                pl.col("day").dt.year().alias("year"),
                pl.when(pl.col("label_1y").is_null()).then(pl.lit("no_label"))
                .when(pl.col("label_1y") > 0).then(pl.lit("outperform"))
                .otherwise(pl.lit("underperform")).alias("label_class"))
            .group_by("archetype", "year", "label_class").agg(pl.len().alias("n"))
            .sort("archetype", "year", "label_class"))


def _stat_view(r: Results, scope: str, groups: list[str] | None = None,
               metrics: list[str] | None = None) -> pl.DataFrame:
    s = r.stats.filter(pl.col("scope") == scope)
    if groups is not None:
        s = s.filter(pl.col("group").is_in(groups))
    if metrics is not None:
        s = s.filter(pl.col("metric").is_in(metrics))
    return s.rename({"lo": "ci_lo", "hi": "ci_hi"}).select(STAT_COLS)


def _abl_view(a: Ablation, groups: list[str] | None = None,
              metrics: list[str] | None = None) -> pl.DataFrame:
    t = a.table
    if groups is not None:
        t = t.filter(pl.col("group").is_in(groups))
    if metrics is not None:
        t = t.filter(pl.col("metric").is_in(metrics))
    return t.rename({"lo": "ci_lo", "hi": "ci_hi"}).with_columns(
        pl.lit("ablation").alias("scope")).select(STAT_COLS)


def tab05_main_results(r: Results, a: Ablation | None = None) -> pl.DataFrame:
    """Probability metrics of the walk-forward grader on out-of-time predictions, with the
    naive base-rate baseline and, when an ablation is given, the price-only model (scope
    `ablation`, all archetypes, same symbol-days; `*_diff` = news minus price-only)."""
    s = _stat_view(r, "model", metrics=[
        "brier_model", "brier_naive", "brier_improvement", "auc", "accuracy_model",
        "accuracy_naive", "base_rate_outperform"]).with_columns(
        pl.lit("walk-forward, every graded row is out of time; blocks = year").alias("note"))
    if a is None:
        note = pl.DataFrame({"scope": ["model"], "group": ["ALL"],
                             "metric": ["price_only_baseline"], "n": [None], "n_blocks": [None],
                             "estimate": [None], "ci_lo": [None], "ci_hi": [None],
                             "note": ["not run: no price-only model in this run"]},
                            schema=s.schema)
        return pl.concat([s, note])
    ab = _abl_view(a, ["ALL"]).with_columns(pl.lit(
        "paired with the price-only model on the same symbol-days; blocks = year").alias("note"))
    return pl.concat([s, ab])


def tab08_news_ablation(a: Ablation) -> pl.DataFrame:
    """Price-only versus +news, all archetypes and each archetype, paired block bootstrap."""
    return a.table.rename({"lo": "ci_lo", "hi": "ci_hi"}).with_columns(pl.lit(
        f"paired block bootstrap, blocks = decision year, {a.settings['n_resamples']} "
        f"resamples, seed {a.settings['seed']}; diff = news minus price-only; the news archetype "
        "is small, see n").alias("method"))


def tab06_robustness(r: Results) -> pl.DataFrame:
    """Block-bootstrap results for the decision-level metrics by archetype and VIX tercile."""
    m = ["agreement_rate", "mean_return_gap", "share_model_agreed_good"]
    s = pl.concat([_stat_view(r, "archetype", metrics=m), _stat_view(r, "vix_tercile",
                                                                     metrics=m)])
    return s.with_columns(pl.lit(
        f"block bootstrap, blocks = decision year, {r.settings['n_resamples']} resamples, "
        f"seed {r.settings['seed']}, 95 percent percentile interval").alias("method"))


def tab07_real_proxy() -> pl.DataFrame:
    return pl.DataFrame(schema={"metric": pl.Utf8, "value": pl.Utf8, "note": pl.Utf8})


def write_csv(df: pl.DataFrame, path: Path) -> None:
    df.write_csv(path, float_precision=6)
