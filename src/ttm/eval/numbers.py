"""paper/numbers.json: one entry per {{placeholder}} in paper/paper.md.

Entry = {"value": <str|number|list>, "note": <where it came from>} or
        {"value": null, "reason": <why it cannot be computed>}.
Nothing is hand-edited; a value is either computed from the inputs or null with a reason.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import polars as pl

from ttm.eval.analysis import Results

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")
REPO = Path(__file__).resolve().parents[3]
D20 = "no honest out-of-sample, decision 20"
HUMAN = "to be supplied by the authors; not derivable from data"


def placeholders(paper: Path) -> list[str]:
    return sorted(set(PLACEHOLDER.findall(paper.read_text(encoding="utf-8"))))


def check_placeholders(paper: Path, numbers: Path) -> list[str]:
    """Problems found: tokens missing from numbers.json, or null values without a reason."""
    if not numbers.exists():
        return [f"{numbers} does not exist"]
    data = json.loads(numbers.read_text(encoding="utf-8"))
    bad = []
    for tok in placeholders(paper):
        e = data.get(tok)
        if not isinstance(e, dict) or "value" not in e:
            bad.append(f"missing: {tok}")
        elif e["value"] is None and not str(e.get("reason", "")).strip():
            bad.append(f"null without reason: {tok}")
    return bad


def _v(value, note: str) -> dict:
    return {"value": value, "note": note}


def _null(reason: str) -> dict:
    return {"value": None, "reason": reason}


def _ci(d: dict, digits: int = 4) -> str:
    est, lo, hi = d["estimate"], d["lo"], d["hi"]
    if math.isnan(lo):
        return f"{est:.{digits}f} (no interval: {d['n_blocks']} block)"
    return f"{est:.{digits}f} (95% CI {lo:.{digits}f} to {hi:.{digits}f}, N={d['n']:,})"


def _list(xs) -> str:
    return ", ".join(str(x) for x in xs)


def build_numbers(res: Results, runs: pl.DataFrame, bars: pl.DataFrame | None,
                  macro: pl.DataFrame | None, data_dir: Path | None) -> dict:
    n: dict[str, dict] = {}
    archs = sorted(runs["archetype"].unique().to_list())
    ex = runs.filter(pl.col("executed"))
    n["replay_start"] = _v(str(runs["start"].min() if "start" in runs.columns
                               else runs["day"].min()), "earliest run start in the runs table")
    n["replay_end"] = _v(str(runs["day"].max()), "last decision day in the runs table")
    n["n_archetypes"] = _v(len(archs), "distinct archetypes in the runs table")
    n["archetype_list"] = _v(_list(archs), "runs table")
    n["n_decisions"] = _v(res.n_rows, "graded 1y decisions: executed, labeled, with a "
                          f"prediction (of {ex.height:,} executed decisions in runs). "
                          "Only 1y is reported (decision 20)")
    # prices and macro
    if bars is not None and bars.height:
        n["n_stocks"] = _v(bars["symbol"].n_unique(), "distinct symbols in bars.parquet")
        n["price_start"] = _v(str(bars["day"].min()), "bars.parquet")
        n["price_end"] = _v(str(bars["day"].max()), "bars.parquet")
        n["price_source"] = _v(_list(sorted(bars["source"].unique().to_list())),
                               "bars.parquet source column")
    else:
        for k in ("n_stocks", "price_start", "price_end", "price_source"):
            n[k] = _null("no bars.parquet given (--data)")
    n["macro_series"] = (_v(_list(sorted(macro["series"].unique().to_list())), "macro.parquet")
                         if macro is not None and macro.height
                         else _null("no macro.parquet given (--data)"))
    n["corp_action_method"] = _v(
        "no adjustment: free prices are unadjusted, a daily move beyond the PSE +-50% limit "
        "cuts the series and is treated as a delisting (decision 21)", "docs/decisions.md 21")
    n["fee_source"] = _v("config/fees.toml (placeholder PSE rates pending confirmation)",
                         "config/fees.toml")
    n["label_definition"] = _v(
        "1y return of the symbol in excess of the equal-weight benchmark, after the fees of the "
        "archetype's own trade; outperform means the label is above zero (decision 16)",
        "docs/decisions.md 16, ttm.labels")
    n["size_grid"] = _null("the decision size grid is not stored in any output table")
    try:
        from ttm.features import build as fb
        n["price_features"] = _v(_list(fb.MARKET), "ttm.features.build.MARKET")
        n["macro_features"] = _v(_list(fb.MACRO), "ttm.features.build.MACRO")
        n["news_features"] = _v(_list(fb.NEWS), "ttm.features.build.NEWS")
    except (ImportError, AttributeError) as e:  # pragma: no cover
        for k in ("price_features", "macro_features", "news_features"):
            n[k] = _null(f"could not read feature lists: {e}")
    n["gbdt_library"] = _v("LightGBM", "pyproject.toml, ttm.model.train")
    try:
        from ttm.model.train import LEARNING_RATE
        n["hyperparameters"] = _v(
            f"fixed: learning_rate={LEARNING_RATE}, subsample=0.7, colsample_bytree=0.7, "
            "reg_lambda=10; chosen per fold on a purged inner validation slice: num_leaves, "
            "min_child_samples, feature set (rank or raw+rank), n_estimators",
            "ttm.model.train, docs/model-calibration.md")
    except (ImportError, AttributeError) as e:  # pragma: no cover
        n["hyperparameters"] = _null(f"could not read model params: {e}")
    n["calibration_sources"] = _null(
        "archetype parameter ranges are design choices bracketing the literature, not "
        "estimates from it (docs/archetypes.md)")
    # news
    news_file = (data_dir / "news.parquet") if data_dir else None
    why = ("no data/news.parquet in this store" if not (news_file and news_file.exists())
           else "news.parquet present but not read by the eval lane")
    for k in ("n_articles", "news_start", "news_end", "news_sources", "news_delta",
              "news_interpretation"):
        n[k] = _null(f"{why}; news features are null in this run, so no news ablation")
    n["news_coverage_gap_year"] = _v(2015, "news coverage starts 2015-02-19 (decision 17)")
    n["news_coverage_note"] = _v("null, not zero (news features are missing, not neutral)",
                                 "decision 17")
    # validation
    n["heldout_archetypes"] = _null(
        "predictions.meta.json records no held-out archetypes; no archetype was held out in "
        "this run")
    fy = res.fold_years
    n["heldout_years"] = _v(
        f"{fy[0]} to {fy[-1]} ({len(fy)} test years); expanding walk-forward, so every test year "
        "is predicted by a model trained only on earlier purged data" if fy else "none",
        "predictions fold_year; every graded row is out of time, there is no separate subset")
    n["n_regimes"] = _v(len(res.years), "decision years among graded rows, the bootstrap blocks; "
                        "an upper bound on independent market episodes")
    n["n_ten_year_windows"] = _null(D20)
    n["horizon_flip_share"] = _null(D20)
    # results
    brier = res.get("model", ALL, "brier_model")
    naive = res.get("model", ALL, "brier_naive")
    imp = res.get("model", ALL, "brier_improvement")
    auc = res.get("model", ALL, "auc")
    if brier and naive:
        n["main_metric_name"] = _v("Brier score on 1y outperformance (lower is better)",
                                   "walk-forward predictions vs realised label > 0")
        n["main_metric_value"] = _v(f"{brier['estimate']:.4f}", f"N={brier['n']:,} symbol-days")
        n["main_metric_ci"] = _v(f"{brier['lo']:.4f} to {brier['hi']:.4f}",
                                 "95% block bootstrap, blocks = decision year, "
                                 f"{res.settings['n_resamples']} resamples")
        n["baseline_metric_value"] = _v(f"{naive['estimate']:.4f}",
                                        "naive: the fold's training base rate as p")
        n["_brier_improvement"] = _v(_ci(imp, 5), "naive minus model Brier; above 0 favours the "
                                     "model")
        n["_auc"] = _v(_ci(auc, 4), "AUC of p_out_1y for outperformance")
    else:
        for k in ("main_metric_name", "main_metric_value", "main_metric_ci",
                  "baseline_metric_value"):
            n[k] = _null("no predictions with p_out_1y among graded rows")
    n["price_only_metric_value"] = _null("no price-only model was trained in this pipeline")
    n["calibration_error"] = (
        _v(f"{res.ece:.4f} (expected calibration error, 10 equal-width bins, N="
           f"{res.n_outcomes:,}; base rate {res.pooled_rate:.3f})", "mean |p - rate| weighted "
           "by bin size, pooled folds")
        if res.ece is not None else _null("no predictions"))
    n["top_features"] = _null("no fitted booster or SHAP values were saved by the model lane")
    per = [(g, res.get("archetype", g, "mean_archetype_ret"))
           for g in archs if res.get("archetype", g, "mean_archetype_ret")]
    if per:
        best = max(per, key=lambda t: t[1]["estimate"])
        worst = min(per, key=lambda t: t[1]["estimate"])
        gn = "mean 1y excess return times target weight per decision"
        n["best_archetype"] = _v(best[0], "highest " + gn)
        n["best_archetype_grade"] = _v(_ci(best[1], 5), gn)
        n["worst_archetype"] = _v(worst[0], "lowest " + gn)
        n["worst_archetype_grade"] = _v(_ci(worst[1], 5), gn)
    else:
        for k in ("best_archetype", "best_archetype_grade", "worst_archetype",
                  "worst_archetype_grade"):
            n[k] = _null("no graded decisions")
    # regimes
    parts = []
    for g in ("low", "mid", "high"):
        d = res.get("vix_tercile", g, "mean_return_gap")
        if d:
            parts.append(f"VIX {g} {_ci(d, 5)}")
    yrs = [(g, res.get("year", g, "mean_return_gap")) for g in
           res.stats.filter(pl.col("scope") == "year")["group"].unique().to_list()]
    yrs = [t for t in yrs if t[1]]
    if yrs:
        lo_y = min(yrs, key=lambda t: t[1]["estimate"])
        hi_y = max(yrs, key=lambda t: t[1]["estimate"])
        parts.append(f"by year the mean gap runs from {lo_y[1]['estimate']:.5f} ({lo_y[0]}) to "
                     f"{hi_y[1]['estimate']:.5f} ({hi_y[0]})")
    n["regime_summary"] = (_v("mean return gap (model minus archetype), all archetypes: "
                              + "; ".join(parts), "tab06_robustness.csv, fig05_regime_split")
                           if parts else _null("no regime rows"))
    allrow = {m: res.get("archetype", ALL, m) for m in
              ("mean_return_gap", "agreement_rate", "share_model_agreed_good")}
    if all(allrow.values()):
        n["robustness_summary"] = _v(
            f"block bootstrap by decision year ({res.settings['n_resamples']} resamples, seed "
            f"{res.settings['seed']}): mean return gap {_ci(allrow['mean_return_gap'], 5)}; "
            f"agreement rate {_ci(allrow['agreement_rate'])}; share of good outcomes the model "
            f"backed {_ci(allrow['share_model_agreed_good'])}. Regime-resampled price paths "
            "were not run", "tab06_robustness.csv")
    else:
        n["robustness_summary"] = _null("no graded decisions")
    # free text and release
    n["authors"] = _null(HUMAN)
    n["affiliation"] = _null(HUMAN)
    n["ethics_status"] = _null(HUMAN)
    n["release_statement"] = _null("release decision is the authors' (HUMAN)")
    n["release_contents"] = _null("release decision is the authors' (HUMAN)")
    n["release_license"] = _null("release decision is the authors' (HUMAN); the PSE EDGE terms "
                                 "forbid redistributing raw prices")
    n["real_data_status"] = _v("none", "decision 3: real contest data is paper 2")
    n["real_proxy_result"] = _v("Not available: no real contest data was obtained.",
                                "tab07_real_proxy_check.csv is empty")
    return n


ALL = "ALL"


def write_numbers(numbers: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(numbers, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8")
