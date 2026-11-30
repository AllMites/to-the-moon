import json

import numpy as np
import polars as pl
import pytest

from ttm.eval import figures
from ttm.eval.__main__ import main
from ttm.eval.analysis import analyse
from ttm.eval.fixture import make_fixture
from ttm.eval.numbers import check_placeholders, placeholders
from ttm.eval.rows import graded_rows
from ttm.grader.__main__ import vix_regimes
from ttm.grader.grade import base_rates_from_meta, grade

README_FILES = (
    [f"{n}.svg" for n in (
        "fig01_pipeline", "fig02_archetype_equity", "fig03_grade_by_archetype",
        "fig04_grade_by_horizon", "fig05_regime_split", "fig06_walkforward_accuracy",
        "fig07_feature_importance", "fig08_news_ablation", "fig09_calibration")]
    + [f"{n}.csv" for n in (
        "tab01_data_sources", "tab02_archetype_params", "tab03_fee_model",
        "tab04_decision_counts", "tab05_main_results", "tab06_robustness",
        "tab07_real_proxy_check")])


@pytest.fixture(scope="module")
def fx():
    return make_fixture(0)


@pytest.fixture(scope="module")
def rows(fx):
    base = base_rates_from_meta(fx["meta"])["1y"]
    return graded_rows(fx["runs"], fx["preds"], vix_regimes(fx["macro"]), base)


def test_rows_reproduce_the_graders_own_tables(fx, rows):
    g = grade(fx["runs"], fx["preds"], vix_regimes(fx["macro"]),
              base_rates=base_rates_from_meta(fx["meta"]))
    res = analyse(rows, n_resamples=50)
    for arch in ("ALL", "momentum", "buyhold"):
        ag = g["agreement"].filter(pl.col("archetype") == arch).row(0, named=True)
        rg = g["return_gap"].filter(pl.col("archetype") == arch).row(0, named=True)
        ls = g["luck_skill"].filter(pl.col("archetype") == arch).row(0, named=True)
        a = res.get("archetype", arch, "agreement_rate")
        assert a["n"] == ag["n"] and a["estimate"] == pytest.approx(ag["agreement_rate"])
        assert res.get("archetype", arch, "mean_return_gap")["estimate"] == pytest.approx(
            rg["mean_gap"])
        assert res.get("archetype", arch, "share_model_agreed_good")["estimate"] == pytest.approx(
            ls["share_model_agreed"])


def test_every_interval_brackets_its_estimate(rows):
    res = analyse(rows, n_resamples=200)
    s = res.stats.filter(pl.col("lo").is_not_nan() & pl.col("lo").is_not_null())
    assert s.height > 50
    assert (s["lo"] <= s["estimate"] + 1e-12).all() and (s["estimate"] <= s["hi"] + 1e-12).all()
    assert (s["n"] > 0).all()


def test_analysis_is_deterministic(rows):
    a = analyse(rows, n_resamples=100, seed=3).stats
    b = analyse(rows, n_resamples=100, seed=3).stats
    assert a.equals(b)


def test_fixture_run_writes_every_file_and_numbers_cover_placeholders(tmp_path, capsys):
    out = tmp_path / "paper" / "figures"
    paper = tmp_path / "paper.md"
    real_paper = __import__("pathlib").Path(__file__).resolve().parents[2] / "paper" / "paper.md"
    paper.write_text(real_paper.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["--fixture", "--out", str(out), "--paper", str(paper), "--resamples", "100"]) == 0
    for f in README_FILES:
        assert (out / f).stat().st_size > 0 or f.startswith("tab07"), f
    for f in README_FILES:
        if f.endswith(".svg"):
            assert (out / f.replace(".svg", ".png")).exists()
    numbers = out.parent / "numbers.json"
    data = json.loads(numbers.read_text(encoding="utf-8"))
    for tok in placeholders(paper):
        assert tok in data
        assert data[tok]["value"] is not None or data[tok]["reason"]
    for tok in ("horizon_flip_share", "n_ten_year_windows"):
        assert data[tok]["value"] is None and "decision 20" in data[tok]["reason"]
    assert main(["--check-placeholders", "--paper", str(paper), "--numbers", str(numbers)]) == 0
    tab = pl.read_csv(out / "tab05_main_results.csv")
    assert {"estimate", "ci_lo", "ci_hi", "n"} <= set(tab.columns)


def test_check_placeholders_flags_a_missing_token(tmp_path):
    paper = tmp_path / "p.md"
    paper.write_text("a {{x}} b {{y}} c {{z}}")
    nums = tmp_path / "n.json"
    nums.write_text(json.dumps({"x": {"value": 1}, "y": {"value": None, "reason": ""}}))
    bad = check_placeholders(paper, nums)
    assert "null without reason: y" in bad and "missing: z" in bad and len(bad) == 2
    assert main(["--check-placeholders", "--paper", str(paper), "--numbers", str(nums)]) == 1


def test_unavailable_figures_say_why(tmp_path):
    p = figures.unavailable(tmp_path, "fig04_grade_by_horizon", figures.UNAVAILABLE[
        "fig04_grade_by_horizon"])
    assert all(x.exists() for x in p)


def test_probability_metrics_are_sane(rows):
    res = analyse(rows, n_resamples=100)
    auc = res.get("model", "ALL", "auc")
    assert auc["estimate"] > 0.55  # the fixture links p to the outcome
    assert 0 <= res.ece <= 1 and np.isfinite(res.pooled_rate)


def test_ablation_paired_and_ci_contains_estimates(fx, rows):
    from ttm.eval.ablation import ablate
    base = base_rates_from_meta(fx["meta_price"])["1y"]
    rows_p = graded_rows(fx["runs"], fx["preds_price"], vix_regimes(fx["macro"]), base)
    a = ablate(rows_p, rows, n_resamples=200, seed=1)
    groups = set(a.table["group"].to_list())
    assert {"ALL", "momentum", "disposition", "buyhold"} <= groups
    t = a.table.filter(pl.col("lo").is_not_nan())
    assert t.height > 30
    assert (t["lo"] <= t["estimate"] + 1e-12).all() and (t["estimate"] <= t["hi"] + 1e-12).all()
    for g in groups:
        for m in ("brier", "auc", "ece", "gap"):
            p, nw, d = (a.get(g, f"{m}_{k}") for k in ("price", "news", "diff"))
            assert d["estimate"] == pytest.approx(nw["estimate"] - p["estimate"])
    # the fixture's news-side probability is the better one (price-only is shrunk and noised)
    assert a.get("ALL", "brier_diff")["estimate"] < 0 < a.get("ALL", "auc_diff")["estimate"]
    assert a.table.equals(ablate(rows_p, rows, n_resamples=200, seed=1).table)


def test_fixture_run_fills_ablation_numbers_and_figures(tmp_path):
    out = tmp_path / "paper" / "figures"
    assert main(["--fixture", "--out", str(out), "--paper", str(tmp_path / "none.md"),
                 "--resamples", "100"]) == 0
    data = json.loads((out.parent / "numbers.json").read_text(encoding="utf-8"))
    for k in ("price_only_metric_value", "news_delta", "news_interpretation", "top_features"):
        assert data[k]["value"] is not None, k
    assert "95% CI" in data["news_delta"]["value"]
    assert (out / "tab08_news_ablation.csv").stat().st_size > 0
    for f in ("fig07_feature_importance", "fig08_news_ablation"):
        assert "Not produced" not in (out / f"{f}.svg").read_text(encoding="utf-8")


def test_missing_base_rate_is_loud(fx, capsys):
    rows = graded_rows(fx["runs"], fx["preds"], None, {})
    assert (rows["base"] == 0.5).all()
    assert "no training base rate" in capsys.readouterr().err


def test_importance_sums_a_features_rank_copy_and_raw_column():
    """Key names come from ttm.model itself, so a prefix change there cannot go unnoticed."""
    from ttm.model.calibrate import rank_cols
    xr = rank_cols(["dd_252"])[0]
    meta = {"importances_1y": {"2020": {xr: 0.3, "dd_252": 0.2, "cpi_yoy": 0.5},
                               "2021": {xr: 0.6, "cpi_yoy": 0.4}}}
    fi = figures.feature_importance(meta)
    assert sorted(fi["feature"].to_list()) == ["cpi_yoy", "dd_252"]
    row = fi.filter(pl.col("feature") == "dd_252").row(0, named=True)
    assert row["mean_gain"] == pytest.approx(0.55) and row["min_gain"] == pytest.approx(0.5)
