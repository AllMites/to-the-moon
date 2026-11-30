"""Figures fig01..fig09. Plain axes, labels, N in the labels, intervals shown. Each figure is
written as SVG (the README name) and PNG. A figure whose data does not exist in this run is
drawn as a one-line notice with the reason, never as invented data."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ttm.eval.analysis import Results
from ttm.eval.rows import ALL

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none"})
UNAVAILABLE = {
    "fig02_archetype_equity": "Equity curves need the replay engine's equity series, which the "
                              "run table does not store. Not produced in this run.",
    "fig04_grade_by_horizon": "10y grades have no honest out-of-sample (decision 20). "
                              "Not produced.",
    "fig07_feature_importance": "No fitted booster or SHAP values were saved by the model lane. "
                                "Not produced.",
    "fig08_news_ablation": "No news features in this run (no data/news.parquet), so no "
                           "with/without-news comparison exists. Not produced.",
}


def _save(fig, out: Path, name: str) -> list[Path]:
    paths = []
    for ext in ("svg", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def unavailable(out: Path, name: str, reason: str) -> list[Path]:
    fig, ax = plt.subplots(figsize=(6, 1.6))
    ax.axis("off")
    ax.text(0, 0.5, f"{name}\n{reason}", wrap=True, va="center", fontsize=9)
    return _save(fig, out, name)


def fig01_pipeline(out: Path) -> list[Path]:
    steps = ["Replay engine\n(daily PSE bars,\nfees and tax)", "Archetype agents\n(decisions)",
             "Decision log\n(runs table,\n1y label)", "Features at date\n(price, macro, news)",
             "Walk-forward\nLightGBM\n(purge, embargo)", "Grader\n(agreement, gap,\ncalibration)"]
    fig, ax = plt.subplots(figsize=(10, 1.8))
    ax.axis("off")
    for i, s in enumerate(steps):
        x = i * 1.6
        ax.text(x, 0.5, s, ha="center", va="center", fontsize=8,
                bbox={"boxstyle": "square,pad=0.5", "fc": "white", "ec": "black"})
        if i:
            ax.annotate("", xy=(x - 0.62, 0.5), xytext=(x - 0.98, 0.5),
                        arrowprops={"arrowstyle": "->"})
    ax.set_xlim(-0.8, 8.8)
    ax.set_ylim(0, 1)
    return _save(fig, out, "fig01_pipeline")


def _forest(ax, res: Results, scope: str, groups: list[str], metric: str, xlabel: str,
            ref: float | None = None) -> None:
    ys, labels = [], []
    for i, g in enumerate(groups):
        d = res.get(scope, g, metric)
        if d is None:
            continue
        y = len(groups) - i
        ys.append(y)
        labels.append(f"{g} (N={d['n']:,})")
        lo, hi = d["lo"], d["hi"]
        err = None if np.isnan(lo) else [[d["estimate"] - lo], [hi - d["estimate"]]]
        ax.errorbar([d["estimate"]], [y], xerr=err, fmt="o", color="black", capsize=3)
    ax.set_yticks(ys, labels)
    ax.set_xlabel(xlabel)
    if ref is not None:
        ax.axvline(ref, color="grey", lw=0.8, ls="--")


def fig03_grade_by_archetype(res: Results, out: Path) -> list[Path]:
    groups = [g for g in res.stats.filter(res.stats["scope"] == "archetype")["group"].unique(
        maintain_order=True).to_list()]
    fig, axes = plt.subplots(1, 3, figsize=(14, 2.8))
    _forest(axes[0], res, "archetype", groups, "agreement_rate",
            "agreement with the model, rate")
    _forest(axes[1], res, "archetype", groups, "mean_return_gap",
            "mean return gap (model minus archetype)", 0.0)
    _forest(axes[2], res, "archetype", groups, "share_model_agreed_good",
            "share of good outcomes the model backed")
    fig.suptitle("1y decisions by archetype; 95% block-bootstrap intervals (blocks = decision "
                 "year). No archetype held out in this run.", fontsize=9)
    return _save(fig, out, "fig03_grade_by_archetype")


def fig05_regime_split(res: Results, out: Path) -> list[Path]:
    years = [g for g in res.stats.filter(res.stats["scope"] == "year")["group"].to_list()
             if res.get("year", g, "agreement_rate")]
    years = list(dict.fromkeys(years))
    terc = ["low", "mid", "high"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5))
    for r, (metric, label, ref) in enumerate([("agreement_rate", "agreement rate", None),
                                              ("mean_return_gap", "mean return gap", 0.0)]):
        ax = axes[r, 0]
        for i, y in enumerate(years):
            d = res.get("year", y, metric)
            err = None if np.isnan(d["lo"]) else [[d["estimate"] - d["lo"]],
                                                  [d["hi"] - d["estimate"]]]
            ax.errorbar([i], [d["estimate"]], yerr=err, fmt="o", color="black", capsize=2)
        ax.set_xticks(range(len(years)), [f"{y}" for y in years], rotation=60)
        ax.set_ylabel(label)
        ax.set_xlabel("decision year (blocks = month)")
        if ref is not None:
            ax.axhline(ref, color="grey", lw=0.8, ls="--")
        ax = axes[r, 1]
        _forest(ax, res, "vix_tercile", terc, metric, label, ref)
        ax.set_ylabel("VIX tercile")
    fig.suptitle("All archetypes pooled, 1y; 95% block-bootstrap intervals", fontsize=9)
    fig.tight_layout()
    return _save(fig, out, "fig05_regime_split")


def fig06_walkforward(res: Results, out: Path) -> list[Path]:
    ys = res.fold_years
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, m, lab in [(axes[0], "brier_improvement",
                        "Brier improvement over base rate (naive minus model)"),
                       (axes[1], "auc", "AUC")]:
        for i, y in enumerate(ys):
            d = res.get("model_year", str(y), m)
            if d is None:
                continue
            err = None if np.isnan(d["lo"]) else [[d["estimate"] - d["lo"]],
                                                  [d["hi"] - d["estimate"]]]
            ax.errorbar([i], [d["estimate"]], yerr=err, fmt="o", color="black", capsize=2)
        ax.set_xticks(range(len(ys)), [str(y) for y in ys], rotation=60)
        ax.set_xlabel("test year (model never trained on it)")
        ax.set_ylabel(lab)
        ax.axhline(0.0 if m != "auc" else 0.5, color="grey", lw=0.8, ls="--")
    fig.suptitle("Expanding walk-forward: every year shown is out of time; 95% intervals, "
                 "blocks = month", fontsize=9)
    fig.tight_layout()
    return _save(fig, out, "fig06_walkforward_accuracy")


def fig09_calibration(res: Results, out: Path) -> list[Path]:
    c = res.calibration
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, label="perfect calibration")
    ax.axhline(res.pooled_rate, color="grey", lw=0.8, ls="--",
               label=f"base rate {res.pooled_rate:.3f}")
    if c.height:
        ax.plot(c["mean_p"], c["outperform_rate"], "o-", color="black", label="grader")
        for p, r, n in zip(c["mean_p"], c["outperform_rate"], c["n"], strict=True):
            ax.annotate(f"{n:,}", (p, r), textcoords="offset points", xytext=(3, 4), fontsize=6)
    ax.set_xlabel("mean predicted probability of outperforming (bin)")
    ax.set_ylabel("realised outperformance rate")
    ax.set_title(f"Calibration, walk-forward, 1y (N={res.n_outcomes:,} symbol-days; "
                 "bin N shown)", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    return _save(fig, out, "fig09_calibration")


def all_figures(res: Results, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = fig01_pipeline(out)
    for name, why in UNAVAILABLE.items():
        paths += unavailable(out, name, why)
    paths += fig03_grade_by_archetype(res, out)
    paths += fig05_regime_split(res, out)
    paths += fig06_walkforward(res, out)
    paths += fig09_calibration(res, out)
    return paths


__all__ = ["ALL", "UNAVAILABLE", "all_figures"]
