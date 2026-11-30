from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from ttm.grader import JoinLossError, grade, join
from ttm.grader.__main__ import main

D1, D2 = date(2020, 1, 2), date(2021, 6, 1)


def _runs() -> pl.DataFrame:
    # archetype, symbol, day, action, weight, executed, label_1y, label_10y
    rows = [
        ("mom", "A", D1, "buy", 0.2, True, 0.10, None),
        ("mom", "B", D1, "sell", 0.0, True, -0.05, None),
        ("dca", "A", D2, "buy", 0.1, True, -0.20, 0.5),
        ("dca", "B", D2, "buy", 0.1, False, 1.0, 1.0),  # unexecuted: label must be ignored
        ("dca", "C", D2, "buy", 0.3, True, None, None),  # executed, no label yet
    ]
    cols = ["archetype", "symbol", "day", "action", "weight", "executed", "label_1y",
            "label_10y"]
    df = pl.DataFrame(rows, schema=cols, orient="row")
    return df.with_columns(
        pl.int_range(0, df.height).alias("run_id"), pl.lit("p").alias("params_id"),
        (pl.col("weight") * 1e5).alias("notional"),
        pl.col("label_1y").alias("label_risk_1y"), pl.col("label_10y").alias("label_risk_10y"),
        pl.lit("equal_weight").alias("benchmark"))


def _preds() -> pl.DataFrame:
    rows = [
        ("A", D1, 2020, 0.7, None, 0.3, "buy"),
        ("B", D1, 2020, 0.6, None, 0.1, "buy"),
        ("A", D2, 2021, 0.3, 0.8, 0.0, "sell"),
        ("B", D2, 2021, 0.9, 0.9, 0.9, "buy"),
        ("C", D2, 2021, 0.5, 0.5, 0.5, "buy"),
    ]
    return pl.DataFrame(rows, schema=["symbol", "day", "fold_year", "p_out_1y", "p_out_10y",
                                      "model_weight", "model_action"], orient="row")


def _row(df: pl.DataFrame, **keys) -> dict:
    out = df.filter(pl.all_horizontal(pl.col(k) == v for k, v in keys.items()))
    assert out.height == 1, out
    return out.row(0, named=True)


def test_agreement_hand_computed():
    a = grade(_runs(), _preds())["agreement"]
    assert _row(a, archetype="mom", horizon="1y") == {
        "archetype": "mom", "horizon": "1y", "n": 2, "n_agree": 1, "agreement_rate": 0.5}
    assert _row(a, archetype="dca", horizon="1y")["n_agree"] == 0
    assert _row(a, archetype="ALL", horizon="1y")["agreement_rate"] == pytest.approx(1 / 3)
    assert _row(a, archetype="dca", horizon="10y")["n"] == 1
    assert a.filter((pl.col("archetype") == "mom") & (pl.col("horizon") == "10y")).height == 0


def test_return_gap_hand_computed():
    g = grade(_runs(), _preds())["return_gap"]
    mom = _row(g, archetype="mom", horizon="1y")
    # gap = label * (model_weight - weight): 0.10*(0.3-0.2)=0.01, -0.05*(0.1-0.0)=-0.005
    assert mom["mean_archetype_ret"] == pytest.approx((0.02 + 0.0) / 2)
    assert mom["mean_model_ret"] == pytest.approx((0.03 - 0.005) / 2)
    assert mom["mean_gap"] == pytest.approx(0.0025)
    assert _row(g, archetype="dca", horizon="1y")["mean_gap"] == pytest.approx(0.02)
    assert _row(g, archetype="dca", horizon="10y")["mean_gap"] == pytest.approx(-0.05)
    assert _row(g, archetype="ALL", horizon="1y")["sum_gap"] == pytest.approx(0.025)


def test_unexecuted_and_null_labels_excluded_and_counted():
    t = grade(_runs(), _preds())
    # the unexecuted dca/B row has label 1.0 and model_weight 0.9; including it would move these
    assert _row(t["return_gap"], archetype="dca", horizon="1y")["n"] == 1
    e = _row(t["exclusions"], archetype="dca", horizon="1y")
    assert (e["n_total"], e["n_unexecuted"], e["n_null_label"], e["n_no_prediction"],
            e["n_graded"]) == (3, 1, 1, 0, 1)
    assert _row(t["exclusions"], archetype="ALL", horizon="10y")["n_null_label"] == 3


def test_luck_skill():
    ls = grade(_runs(), _preds())["luck_skill"]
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
                regime="low")["mean_gap"] == pytest.approx(0.0025)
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
    assert names == ["agreement", "by_regime", "exclusions", "luck_skill", "return_gap"]
    assert "vix_tercile" in set(pl.read_parquet(out / "by_regime.parquet")["regime_kind"])
    _preds().head(2).write_parquet(tmp_path / "preds.parquet")
    assert main(["--runs", str(tmp_path / "runs.parquet"), "--preds",
                 str(tmp_path / "preds.parquet"), "--out", str(out)]) == 2
