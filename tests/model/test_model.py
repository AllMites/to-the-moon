import shutil
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from ttm.data import fixtures, store
from ttm.features import FEATURES
from ttm.labels.outcome import add_years
from ttm.model import (
    OUT_SCHEMA,
    LeakError,
    action,
    build_dataset,
    check_features,
    fit_predict,
    kelly_weight,
    purge,
    validate_split,
    vol_target_weight,
    walk_forward,
)
from ttm.model.__main__ import main
from ttm.model.split import year_block
from ttm.model.train import load_store

Y = 2014


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixtures.build(tmp_path_factory.mktemp("store"))


@pytest.fixture(scope="module")
def data(root):
    bars, r = load_store(root)
    return build_dataset(bars, r, predict_every=5, train_every=5)


@pytest.fixture(scope="module")
def wf(data):
    return walk_forward(data, seed=0)


def _scramble_after(src, dst, cutoff: date, seed: int = 1):
    """Copy the store, then randomize every bar and macro value dated after `cutoff`."""
    shutil.copytree(src, dst)
    rng = np.random.default_rng(seed)
    bars = pl.read_parquet(dst / store.BARS)
    late = (bars["day"] > cutoff) | (bars["as_of"] > cutoff)
    f = pl.Series(np.where(late.to_numpy(), rng.uniform(0.2, 5.0, bars.height), 1.0))
    bars = bars.with_columns([(pl.col(c) * f).alias(c) for c in
                              ("open", "high", "low", "close", "value")])
    bars.write_parquet(dst / store.BARS)
    macro = pl.read_parquet(dst / store.MACRO)
    late = (macro["period"] > cutoff) | (macro["as_of"] > cutoff)
    g = pl.Series(np.where(late.to_numpy(), rng.uniform(0.2, 5.0, macro.height), 1.0))
    macro.with_columns(pl.col("value") * g).write_parquet(dst / store.MACRO)
    return dst


def _rows(n: int, start: date, step: int, years: int) -> pl.DataFrame:
    days = [start + timedelta(days=step * i) for i in range(n)]
    ends = [add_years(d, years) for d in days]
    return pl.DataFrame({"day": days, "label_end_1y": ends})


# --- leak validator -----------------------------------------------------------------------

def test_validator_rejects_random_split():
    rows = _rows(1500, date(2010, 1, 4), 2, 1)
    rng = np.random.default_rng(0)
    train = rows.filter(pl.Series(rng.random(rows.height) < 0.7))
    s, e = year_block(2012)
    with pytest.raises(LeakError):
        validate_split(train, "label_end_1y", s, e)


def test_validator_rejects_unpurged_expanding_split():
    rows = _rows(1500, date(2010, 1, 4), 2, 1)
    s, e = year_block(2012)
    unpurged = rows.filter(pl.col("day") < s)  # 2011 labels run into 2012
    with pytest.raises(LeakError):
        validate_split(unpurged, "label_end_1y", s, e)
    purged = purge(unpurged, "label_end_1y", s, e)
    validate_split(purged, "label_end_1y", s, e)
    assert purged["label_end_1y"].max() < s and purged.height < unpurged.height


def test_validator_embargo_after_test_block():
    s, e = year_block(2012)
    after = pl.DataFrame({"day": [e + timedelta(days=30), e + timedelta(days=500)],
                          "label_end_1y": [e + timedelta(days=400), e + timedelta(days=900)]})
    with pytest.raises(LeakError):
        validate_split(after, "label_end_1y", s, e)
    assert purge(after, "label_end_1y", s, e)["day"].to_list() == [e + timedelta(days=500)]


def test_pipeline_runs_validator(data, monkeypatch):
    import ttm.model.train as t

    def leaky(rows, horizon, test_year, embargo_days):
        return rows.filter(pl.col("is_train") & pl.col(f"label_{horizon}").is_not_null())

    monkeypatch.setattr(t, "walk_forward_train", leaky)
    with pytest.raises(LeakError):
        t.walk_forward(data)


# --- walk-forward --------------------------------------------------------------------------

def test_columns_and_folds(wf):
    pred, meta = wf
    assert pred.schema == pl.Schema(OUT_SCHEMA)
    fitted = [f["test_year"] for f in meta["folds"] if f["fitted"]]
    assert fitted == list(range(2012, 2021))
    assert set(pred["fold_year"].unique()) == set(fitted)
    assert (pred["day"].dt.year() == pred["fold_year"]).all()
    assert pred["p_out_10y"].null_count() == pred.height  # fixture: no 10y window fits
    assert set(pred["model_action"].unique()) <= {"buy", "sell", "hold"}
    w = pred["model_weight"].drop_nulls()
    assert w.min() >= 0 and w.max() <= 1


def test_training_labels_end_before_test_block(data):
    from ttm.model.split import walk_forward_train
    for y in range(2012, 2021):
        tr = walk_forward_train(data.rows, "1y", y)
        assert tr.height and tr["label_end_1y"].max() < date(y, 1, 1)


def test_future_scramble_leaves_past_predictions(root, wf, tmp_path):
    other = _scramble_after(root, tmp_path / "scr", date(Y, 12, 31))
    bars, r = load_store(other)
    pred2, _ = walk_forward(build_dataset(bars, r, predict_every=5, train_every=5), seed=0)
    keep = pl.col("fold_year") <= Y
    a, b = wf[0].filter(keep), pred2.filter(keep)
    assert a.height > 0
    assert a.equals(b)
    later = pl.col("fold_year") > Y + 1
    assert not wf[0].filter(later).equals(pred2.filter(later))  # the scramble did bite


def test_midyear_scramble_leaves_earlier_days(root, wf, tmp_path):
    """Scrambling prices after mid-year Y may change predictions only on later days.

    The year-end scramble above cannot see a missing purge (no 1y label from before Y ends
    after Y). Here training labels of fold Y end inside the scrambled part of Y unless
    purged, so a missing purge changes every fold-Y prediction, and feature lookahead of a
    single day changes the predictions just before the cutoff."""
    cut = date(Y, 6, 30)
    other = _scramble_after(root, tmp_path / "scr", cut)
    bars, r = load_store(other)
    pred2, _ = walk_forward(build_dataset(bars, r, predict_every=5, train_every=5), seed=0)
    keep = pl.col("day") <= cut
    a, b = wf[0].filter(keep), pred2.filter(keep)
    assert a.filter(pl.col("fold_year") == Y).height > 0
    assert a.equals(b)


def test_no_bar_day_gets_prediction_row_not_training_row(root):
    """Archetypes trade illiquid names on days without a bar; the grader needs a row."""
    bars, r = load_store(root)
    s = min(bars)
    gap = bars[s][40].day
    bars = {**bars, s: [b for b in bars[s] if b.day != gap]}
    ds = build_dataset(bars, r, start=bars[s][0].day, end=bars[s][80].day)
    row = ds.rows.filter((pl.col("symbol") == s) & (pl.col("day") == gap))
    assert row.height == 1 and not row["is_train"][0]
    assert ds.rows.filter(pl.col("is_train"))["label_1y"].null_count() < ds.rows.filter(
        pl.col("is_train")).height


def test_deterministic_with_seed(data, wf):
    again, _ = walk_forward(data, seed=0)
    assert again.equals(wf[0])
    other, _ = walk_forward(data, seed=5)
    assert not other["p_out_1y"].equals(wf[0]["p_out_1y"])


def test_fit_predict_holdout_year(data):
    out = fit_predict([2010, 2011, 2012, 2016, 2017], 2014, drop_archetypes=["dca"], data=data)
    assert out.schema == pl.Schema(OUT_SCHEMA)
    assert out.height and (out["fold_year"] == 2014).all()
    with pytest.raises(LeakError):
        fit_predict([2013, 2014], 2014, data=data)


def test_features_are_market_state_only(data):
    assert set(data.features) <= set(FEATURES)
    for bad in (["archetype"], ["param_k"], ["mom_5", "archetype_id"]):
        with pytest.raises(ValueError):
            check_features(bad)


# --- sizing --------------------------------------------------------------------------------

@pytest.mark.parametrize("vol", [None, 0.05, 0.2, 0.8])
def test_sizing_monotone_and_bounded(vol):
    ps = np.linspace(0, 1, 101)
    for f in (lambda p: kelly_weight(p), lambda p: kelly_weight(p, payoff=2, fraction=1.0),
              lambda p: vol_target_weight(p, vol)):
        w = np.array([f(p) for p in ps])
        assert np.all(np.diff(w) >= -1e-15)
        assert w.min() >= 0 and w.max() <= 1


def test_sizing_edges_and_actions():
    assert kelly_weight(0.5) == 0 and kelly_weight(0.2) == 0 and kelly_weight(0.9) > 0
    assert vol_target_weight(1.0, 0.01) == 1.0  # capped
    assert action(0.5, 0.1) == "buy" and action(0.0, 0.3) == "sell"
    assert action(0.32, 0.3) == "hold"
    with pytest.raises(ValueError):
        kelly_weight(1.5)


# --- CLI -----------------------------------------------------------------------------------

def test_cli_fixture_end_to_end(tmp_path):
    out = tmp_path / "pred.parquet"
    assert main(["--fixture", "--out", str(out), "--predict-every", "5"]) == 0
    df = pl.read_parquet(out)
    assert df.columns == list(OUT_SCHEMA) and df.height > 0
    assert (tmp_path / "pred.meta.json").exists()
