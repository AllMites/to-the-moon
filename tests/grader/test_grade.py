from __future__ import annotations

import json
from datetime import date

import polars as pl
import pytest

from ttm.grader import JoinLossError, grade, join
from ttm.grader.__main__ import main

D1, D2 = date(2020, 1, 2), date(2021, 6, 1)
BOTH = ("1y", "10y")


def _runs() -> pl.DataFrame:
    # run_id, archetype, symbol, day, action, weight, executed, label_1y, label_10y
    # Run 0 decides A and B on D1; run 1 decides A, B, C on D2.
    rows = [
        (0, "mom", "A", D1, "buy", 0.2, True, 0.10, None),
        (0, "mom", "B", D1, "sell", 0.0, True, -0.05, None),
        (1, "dca", "A", D2, "buy", 0.1, True, -0.20, 0.5),
        (1, "dca", "B", D2, "buy", 0.1, False, 1.0, 1.0),  # unexecuted: label must be ignored
        (1, "dca", "C", D2, "buy", 0.3, True, None, None),  # executed, no label yet
    ]
    cols = ["run_id", "archetype", "symbol", "day", "action", "weight", "executed",
            "label_1y", "label_10y"]
    df = pl.DataFrame(rows, schema=cols, orient="row")
    return df.with_columns(
        pl.lit("p").alias("params_id"),
        (pl.col("weight") * 1e5).alias("notional"),
        pl.col("label_1y").alias("label_risk_1y"), pl.col("label_10y").alias("label_risk_10y"),
        pl.lit("equal_weight").alias("benchmark"))


def _preds() -> pl.DataFrame:
    rows = [
        ("A", D1, 2020, 0.7, None, 0.3, "buy"),
        ("B", D1, 2020, 0.6, None, 0.0, "hold"),
        ("A", D2, 2021, 0.3, 0.8, 0.2, "hold"),
        ("B", D2, 2021, 0.9, 0.9, 0.9, "buy"),
        ("C", D2, 2021, 0.5, 0.5, 0.5, "buy"),
    ]
    return pl.DataFrame(rows, schema=["symbol", "day", "fold_year", "p_out_1y", "p_out_10y",
                                      "model_weight", "model_action"], orient="row")


def _row(df: pl.DataFrame, **keys) -> dict:
    out = df.filter(pl.all_horizontal(pl.col(k) == v for k, v in keys.items()))
    assert out.height == 1, out
    return out.row(0, named=True)


def test_like_for_like_weights_hand_computed():
    j, _ = join(_runs(), _preds())
    w = dict(zip(zip(j["run_id"], j["symbol"]), j["model_w_lfl"], strict=True))
    # run 0 / D1: gross 0.2, model sum 0.3 -> A 0.3*0.2/0.3 = 0.2, B 0
    assert w[(0, "A")] == pytest.approx(0.2) and w[(0, "B")] == 0
    # run 1 / D2: executed A, C (B unexecuted): gross 0.4, model sum 0.7
    assert w[(1, "A")] == pytest.approx(0.2 * 0.4 / 0.7)
    assert w[(1, "C")] == pytest.approx(0.5 * 0.4 / 0.7)
    assert w[(1, "B")] is None
    # the model spends exactly the archetype's gross per (run, day)
    assert w[(1, "A")] + w[(1, "C")] == pytest.approx(0.4)


def test_agreement_hand_computed():
    a = grade(_runs(), _preds(), horizons=BOTH)["agreement"]
    # A buy/buy agrees; B: archetype sells and the model holds none of B -> agrees
    assert _row(a, archetype="mom", horizon="1y") == {
        "archetype": "mom", "horizon": "1y", "n": 2, "n_agree": 2, "agreement_rate": 1.0}
    assert _row(a, archetype="dca", horizon="1y")["n_agree"] == 0  # buy vs hold
    assert _row(a, archetype="ALL", horizon="1y")["agreement_rate"] == pytest.approx(2 / 3)
    assert _row(a, archetype="dca", horizon="10y")["n"] == 1
    assert a.filter((pl.col("archetype") == "mom") & (pl.col("horizon") == "10y")).height == 0


def test_return_gap_hand_computed():
    g = grade(_runs(), _preds(), horizons=BOTH)["return_gap"]
    mom = _row(g, archetype="mom", horizon="1y")
    # gap = label * (model_w_lfl - weight): 0.10*(0.2-0.2)=0, -0.05*(0-0)=0
    # (raw model_weight 0.3 would give 0.01: the per-name scale mismatch)
    assert mom["mean_archetype_ret"] == pytest.approx((0.02 + 0.0) / 2)
    assert mom["mean_model_ret"] == pytest.approx(0.01)
    assert mom["mean_gap"] == pytest.approx(0.0)
    lfl_a = 0.2 * 0.4 / 0.7
    assert _row(g, archetype="dca", horizon="1y")["mean_gap"] == pytest.approx(
        -0.20 * (lfl_a - 0.1))
    assert _row(g, archetype="dca", horizon="10y")["mean_gap"] == pytest.approx(
        0.5 * (lfl_a - 0.1))
    assert _row(g, archetype="ALL", horizon="1y")["sum_gap"] == pytest.approx(
        -0.20 * (lfl_a - 0.1))


def test_default_grades_1y_only():
    t = grade(_runs(), _preds())
    for name, df in t.items():
        assert set(df["horizon"]) == {"1y"}, name
    with pytest.raises(ValueError):
        grade(_runs(), _preds(), horizons=("5y",))


def test_calibration_hand_computed():
    c = grade(_runs(), _preds())["calibration"]
    assert c.columns == ["horizon", "fold_year", "bin_lo", "bin_hi", "n", "mean_p",
                         "outperform_rate"]
    # 1y graded: A/D1 p .7 label +.10, B/D1 p .6 label -.05 (fold 2020); A/D2 p .3 -.20 (2021)
    r = _row(c, fold_year=2020, bin_lo=0.7)
    assert (r["n"], r["mean_p"], r["outperform_rate"]) == (1, 0.7, 1.0)
    assert _row(c, fold_year=2020, bin_lo=0.6)["outperform_rate"] == 0.0
    assert _row(c, fold_year=2021, bin_lo=0.3)["n"] == 1
    pooled = c.filter(pl.col("fold_year").is_null())
    assert pooled["n"].sum() == 3 and pooled.height == 3


def test_calibration_dedups_shared_predictions():
    runs = pl.concat([_runs(), _runs().with_columns(pl.col("run_id") + 10)])
    c = grade(runs, _preds())["calibration"]
    assert c.filter(pl.col("fold_year").is_null())["n"].sum() == 3


def test_unexecuted_and_null_labels_excluded_and_counted():
    t = grade(_runs(), _preds(), horizons=BOTH)
    # the unexecuted dca/B row has label 1.0 and model_weight 0.9; including it would move these
    assert _row(t["return_gap"], archetype="dca", horizon="1y")["n"] == 1
    e = _row(t["exclusions"], archetype="dca", horizon="1y")
    assert (e["n_total"], e["n_unexecuted"], e["n_null_label"], e["n_no_prediction"],
            e["n_graded"]) == (3, 1, 1, 0, 1)
    assert _row(t["exclusions"], archetype="ALL", horizon="10y")["n_null_label"] == 3


def test_luck_skill():
    ls = grade(_runs(), _preds(), horizons=BOTH)["luck_skill"]
    mom = _row(ls, archetype="mom", horizon="1y")
    # buy A +0.10 scored 0.7 (skill); sell B -0.05 is good, scored 1-0.6=0.4 (luck)
    assert (mom["n_good"], mom["n_good_model_agreed"], mom["n_good_model_below"]) == (2, 1, 1)
    assert mom["share_model_below"] == 0.5
    dca = _row(ls, archetype="dca", horizon="1y")
    assert dca["n_good"] == 0 and dca["share_model_agreed"] is None
    assert _row(ls, archetype="dca", horizon="10y")["share_model_agreed"] == 1.0


def test_regimes_year_and_vix():
    vix = pl.DataFrame({"day": [date(2019, 12, 31), date(2020, 6, 1), date(2021, 5, 31)],
                        "vix": [10.0, 15.0, 30.0]})
    r = grade(_runs(), _preds(), vix)["by_regime"]
    assert _row(r, archetype="mom", horizon="1y", regime_kind="year", regime="2020")["n"] == 2
    assert _row(r, archetype="mom", horizon="1y", regime_kind="vix_tercile",
                regime="low")["mean_gap"] == pytest.approx(0.0)
    assert _row(r, archetype="dca", horizon="1y", regime_kind="vix_tercile",
                regime="high")["n"] == 1
    no_vix = grade(_runs(), _preds())["by_regime"]
    assert set(no_vix["regime_kind"]) == {"year"}


def test_join_loss_fails_loudly():
    preds = _preds().filter(~((pl.col("symbol") == "A") & (pl.col("day") == D1)))
    with pytest.raises(JoinLossError, match=r"1 of 3 gradable rows \(33.3%\)"):
        grade(_runs(), preds)
    _, share = join(_runs(), preds, max_join_loss=0.5)
    assert share == pytest.approx(1 / 3)
    e = _row(grade(_runs(), preds, max_join_loss=0.5)["exclusions"], archetype="mom",
             horizon="1y")
    assert e["n_no_prediction"] == 1 and e["n_graded"] == 1


def test_duplicate_predictions_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        grade(_runs(), pl.concat([_preds(), _preds().head(1)]))


def test_deterministic_and_order_independent():
    a = grade(_runs(), _preds())
    b = grade(_runs().reverse(), _preds().sample(fraction=1.0, shuffle=True, seed=3))
    for k in a:
        assert a[k].equals(b[k]), k


def test_cli_writes_one_parquet_per_table(tmp_path):
    _runs().write_parquet(tmp_path / "runs.parquet")
    _preds().write_parquet(tmp_path / "preds.parquet")
    pl.DataFrame({"series": ["VIX"] * 2, "period": [D1, D2], "value": [12.0, 25.0],
                  "as_of": [D1, D2], "source": ["t", "t"]}).write_parquet(tmp_path / "m.parquet")
    out = tmp_path / "grades"
    assert main(["--runs", str(tmp_path / "runs.parquet"), "--preds",
                 str(tmp_path / "preds.parquet"), "--out", str(out),
                 "--macro", str(tmp_path / "m.parquet")]) == 0
    names = sorted(p.stem for p in out.glob("*.parquet"))
    assert names == ["agreement", "by_regime", "calibration", "exclusions", "luck_skill",
                     "return_gap"]
    assert set(pl.read_parquet(out / "agreement.parquet")["horizon"]) == {"1y"}
    assert "vix_tercile" in set(pl.read_parquet(out / "by_regime.parquet")["regime_kind"])
    _preds().head(2).write_parquet(tmp_path / "preds.parquet")
    assert main(["--runs", str(tmp_path / "runs.parquet"), "--preds",
                 str(tmp_path / "preds.parquet"), "--out", str(out)]) == 2


def test_cli_horizons_10y_warns(tmp_path, capsys):
    _runs().write_parquet(tmp_path / "runs.parquet")
    _preds().write_parquet(tmp_path / "preds.parquet")
    args = ["--runs", str(tmp_path / "runs.parquet"), "--preds",
            str(tmp_path / "preds.parquet"), "--out", str(tmp_path / "g")]
    assert main(args) == 0
    assert "no honest out-of-sample" not in capsys.readouterr().err
    assert main([*args, "--horizons", "1y,10y"]) == 0
    assert "no honest out-of-sample" in capsys.readouterr().err
    assert "10y" in set(pl.read_parquet(tmp_path / "g" / "agreement.parquet")["horizon"])


def test_luck_skill_scores_against_the_fold_base_rate():
    # base 0.8 in fold 2020: buy A p .7 is below it (luck); sell B p .6 is below it (skill)
    ls = grade(_runs(), _preds(), base_rates={"1y": {2020: 0.8, 2021: 0.5}})["luck_skill"]
    mom = _row(ls, archetype="mom", horizon="1y")
    assert (mom["n_good"], mom["n_good_model_agreed"], mom["n_good_model_below"]) == (2, 1, 1)
    # the old fixed 0.5 rule would call buy A skill and sell B luck: same counts, other rows
    ls = grade(_runs(), _preds(), base_rates={"1y": {2020: 0.2}})["luck_skill"]
    assert _row(ls, archetype="mom", horizon="1y")["n_good_model_agreed"] == 1  # A only
    ls = grade(_runs(), _preds(), base_rates={"1y": {2020: 0.65}})["luck_skill"]
    assert _row(ls, archetype="mom", horizon="1y")["n_good_model_agreed"] == 2  # A and B


def test_luck_skill_falls_back_to_half_with_a_warning(capsys):
    grade(_runs(), _preds())
    assert "base rate" in capsys.readouterr().err
    grade(_runs(), _preds(), base_rates={"1y": {2020: 0.5, 2021: 0.5}})
    assert "base rate" not in capsys.readouterr().err


def test_cli_reads_base_rates_from_meta_json_beside_preds(tmp_path, capsys):
    _runs().write_parquet(tmp_path / "runs.parquet")
    _preds().write_parquet(tmp_path / "preds.parquet")
    meta = {"folds": [{"test_year": 2020, "fitted": True, "base_rate_1y": 0.65,
                       "base_rate_10y": None}]}
    (tmp_path / "preds.meta.json").write_text(json.dumps(meta))
    args = ["--runs", str(tmp_path / "runs.parquet"), "--preds", str(tmp_path / "preds.parquet"),
            "--out", str(tmp_path / "g")]
    assert main(args) == 0
    ls = pl.read_parquet(tmp_path / "g" / "luck_skill.parquet")
    assert _row(ls, archetype="mom", horizon="1y")["n_good_model_agreed"] == 2
    assert "base rate" in capsys.readouterr().err  # fold 2021 has no rate: 0.5 fallback
