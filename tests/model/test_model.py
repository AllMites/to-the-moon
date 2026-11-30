import json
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
    apply_sizing,
    build_dataset,
    check_features,
    edge_action,
    fit_predict,
    kelly_edge_weight,
    kelly_weight,
    purge,
    rank_sizing,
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


def test_edge_kelly_prices_bet_at_base_rate():
    # fraction * (p - base) / (1 - base): 0.25 * 0.18 / 0.88
    assert kelly_edge_weight(0.30, 0.12) == pytest.approx(0.25 * 0.18 / 0.88)
    assert kelly_edge_weight(0.12, 0.12) == 0 and kelly_edge_weight(0.05, 0.12) == 0
    assert kelly_edge_weight(0.7, 0.5) == pytest.approx(kelly_weight(0.7))
    assert vol_target_weight(0.56, None, base=0.12) == pytest.approx(0.5)
    assert edge_action(0.15, 0.12) == "buy" and edge_action(0.09, 0.12) == "sell"
    assert edge_action(0.13, 0.12) == "hold"


def _sized_frame(ps, base, day=date(2020, 1, 2)):
    return pl.DataFrame({"symbol": [f"S{i}" for i in range(len(ps))], "day": [day] * len(ps),
                         "p_out_1y": ps, "vol_63": [0.2] * len(ps),
                         "base_rate_1y": [base] * len(ps)})


def test_edge_sizing_acts_below_half():
    """Base rate 0.12: p = 0.3 is a large edge and must buy, though p < 0.5 (the old rule
    needed p > 0.6 and held); p below the base rate sells at weight 0."""
    out = apply_sizing(_sized_frame([0.30, 0.05, 0.125], 0.12), "edge")
    assert out["model_action"].to_list() == ["buy", "sell", "hold"]
    w = out["model_weight"].to_list()
    assert w[0] == pytest.approx(0.25 * 0.18 / 0.88) and w[1] == 0


def test_rank_sizing_top_q_per_day():
    a = _sized_frame([0.1, 0.5, 0.3, 0.2, 0.4], 0.12)
    b = _sized_frame([0.9, 0.8], 0.12, day=date(2020, 1, 3))
    out = rank_sizing(pl.concat([a, b]), q=0.2).sort("day", "symbol")
    assert out["model_action"].to_list() == ["sell", "buy", "hold", "hold", "hold",
                                             "buy", "sell"]
    assert out["model_weight"].to_list() == [0, 1, 0, 0, 0, 1, 0]
    six = rank_sizing(_sized_frame([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 0.12), q=0.2)
    assert six.filter(pl.col("model_action") == "buy")["model_weight"].to_list() == [0.5, 0.5]


def test_meta_base_rate_from_train_labels_per_fold(data, wf):
    from ttm.model.split import walk_forward_train
    _, meta = wf
    for f in meta["folds"]:
        if f["fitted"]:
            tr = walk_forward_train(data.rows, "1y", f["test_year"])
            assert f["base_rate_1y"] == pytest.approx(tr["y_1y"].cast(pl.Float64).mean())
    assert set(meta["sizing_report"]) == {"edge", "rank"}
    assert meta["sizing"] == "edge"


def test_walk_forward_rank_option(data, wf):
    pred, _ = walk_forward(data, seed=0, sizing="rank")
    assert pred.schema == pl.Schema(OUT_SCHEMA)
    assert pred["p_out_1y"].equals(wf[0]["p_out_1y"])
    day = pred.filter(pl.col("day") == pred["day"].max())
    assert day.filter(pl.col("model_action") == "buy").height >= 1
    with pytest.raises(ValueError):
        walk_forward(data, sizing="kelly")


# --- inner validation, rank features, calibration ------------------------------------------

def test_inner_val_strictly_after_rest_and_purged(data):
    from ttm.model.calibrate import VAL_DAYS, inner_split
    from ttm.model.split import walk_forward_train
    seen = 0
    for y in range(2012, 2021):
        tr = walk_forward_train(data.rows, "1y", y)
        fit, val = inner_split(tr, "1y")
        assert val.height and val["day"].min() >= tr["day"].max() - timedelta(days=VAL_DAYS - 1)
        assert fit.height + val.height <= tr.height
        if fit.height:
            seen += 1
            assert fit["day"].max() < val["day"].min()  # strictly earlier
            assert fit["label_end_1y"].max() < val["day"].min()  # purged: labels end before
            dropped = tr.filter((pl.col("day") < val["day"].min())
                                & (pl.col("label_end_1y") >= val["day"].min()))
            assert dropped.height > 0  # the purge did work
    assert seen >= 3


def test_inner_split_holdout_years(data):
    """fit_predict's train years straddle the test year; the slice is still the latest."""
    from ttm.model.calibrate import inner_split
    from ttm.model.split import years_train
    tr = years_train(data.rows, "1y", [2010, 2011, 2012, 2016, 2017], 2014)
    fit, val = inner_split(tr, "1y")
    assert val["day"].dt.year().min() >= 2016 and fit["label_end_1y"].max() < val["day"].min()


def test_test_fold_labels_do_not_change_predictions(data, wf):
    """Scramble: flip every label in year Y. Folds <= Y (whose test rows they are) must give
    identical predictions and identical chosen hyperparameters and calibrator; a later fold
    that trains on year Y must change (the scramble bites)."""
    yr = pl.col("day").dt.year() == Y
    rows = data.rows.with_columns(
        pl.when(yr).then(~pl.col("y_1y")).otherwise(pl.col("y_1y")).alias("y_1y"),
        pl.when(yr).then(-pl.col("label_1y")).otherwise(pl.col("label_1y")).alias("label_1y"))
    from ttm.model.dataset import Dataset
    pred2, meta2 = walk_forward(Dataset(rows, data.benchmark), seed=0)
    keep = pl.col("fold_year") <= Y
    a, b = wf[0].filter(keep), pred2.filter(keep)
    assert a.filter(pl.col("fold_year") == Y).height > 0
    assert a.equals(b)
    f1 = {f["test_year"]: f["hp_1y"] for f in wf[1]["folds"]}
    f2 = {f["test_year"]: f["hp_1y"] for f in meta2["folds"]}
    assert all(f1[y] == f2[y] for y in f1 if y <= Y)
    assert f1[Y]["selected"]  # fold Y really ran the inner selection + calibrator
    later = pl.col("fold_year") >= Y + 2
    assert not wf[0].filter(later)["p_out_1y"].equals(pred2.filter(later)["p_out_1y"])


def test_meta_records_hyperparameters_per_fold(wf):
    from ttm.model.train import CANDIDATES
    _, meta = wf
    fitted = [f for f in meta["folds"] if f["fitted"]]
    sel = [f["hp_1y"] for f in fitted if f["hp_1y"]["selected"]]
    assert sel and meta["calibration"] == "auto"
    for hp in (f["hp_1y"] for f in fitted):
        assert {"features", "num_leaves", "min_child_samples", "n_estimators",
                "calibration", "n_inner_fit", "n_val"} <= set(hp)
    for hp in sel:
        assert len(hp["candidates"]) == len(CANDIDATES)
        assert hp["val_logloss"] == min(c["val_logloss"] for c in hp["candidates"])
        s = hp["calibration_val_brier"]
        assert hp["calibration"] == (min(s, key=s.get) if s else "none")
    rep = meta["calibration_report"]
    assert rep["rows"] > 0 and {"raw", "calibrated"} <= set(rep)


def test_rank_features_within_day(data):
    from ttm.model.calibrate import add_rank_features, rank_cols
    feats = data.features
    rc = rank_cols(feats)
    assert rc and all(c.removeprefix("xr_") in feats for c in rc)
    r = add_rank_features(data.rows, feats)
    v = r[rc[0]].drop_nulls()
    assert v.min() > 0 and v.max() < 1
    day = r["day"][len(r) // 2]
    one = add_rank_features(data.rows.filter(pl.col("day") == day), feats)
    assert one[rc[0]].equals(r.filter(pl.col("day") == day)[rc[0]])  # same-day inputs only


@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibrator_fixes_overconfidence(method):
    from ttm.model.calibrate import fit_calibrator
    rng = np.random.default_rng(0)
    true = rng.uniform(0.1, 0.4, 20000)
    y = (rng.random(true.size) < true).astype(int)
    raw = np.clip(0.25 + 2.5 * (true - 0.25), 0, 1)  # overconfident at both ends
    cal = fit_calibrator(raw[:10000], y[:10000], method)
    p = cal(raw[10000:])
    def err(q):
        return np.mean((q - true[10000:]) ** 2)
    assert err(p) < err(raw[10000:]) and p.min() >= 0.01 and p.max() <= 0.99
    assert fit_calibrator(raw, y, "none") is None


def test_auto_calibration_chosen_inside_slice():
    """auto scores none/platt/isotonic on the later half of the slice only."""
    from ttm.model.calibrate import select_calibrator
    rng = np.random.default_rng(1)
    day = np.repeat(np.arange(200), 50)
    true = rng.uniform(0.1, 0.4, day.size)
    y = (rng.random(day.size) < true).astype(int)
    over = np.clip(0.25 + 2.5 * (true - 0.25), 0, 1)
    cal, used, s = select_calibrator(over, y, day)
    assert used != "none" and cal is not None and s[used] == min(s.values())
    _, used2, s2 = select_calibrator(true, y, day)  # already calibrated
    assert s2["none"] <= s2["platt"] + 1e-3 and s2[used2] == min(s2.values())


# --- CLI -----------------------------------------------------------------------------------

def test_cli_fixture_end_to_end(tmp_path):
    out = tmp_path / "pred.parquet"
    assert main(["--fixture", "--out", str(out), "--predict-every", "5"]) == 0
    df = pl.read_parquet(out)
    assert df.columns == list(OUT_SCHEMA) and df.height > 0
    meta = json.loads((tmp_path / "pred.meta.json").read_text())
    assert all(f["base_rate_1y"] is not None for f in meta["folds"] if f["fitted"])
    assert df["model_action"].value_counts().height > 1  # acts, not hold everywhere
    assert main(["--fixture", "--out", str(out), "--predict-every", "5",
                 "--sizing", "rank"]) == 0


def test_meta_records_normalised_gain_importances(wf):
    _, meta = wf
    imp = meta["importances_1y"]
    fitted = {str(f["test_year"]) for f in meta["folds"] if f["fitted"]}
    assert set(imp) == fitted and imp
    for d in imp.values():
        assert d and all(v >= 0 for v in d.values())
        assert abs(sum(d.values()) - 1.0) < 1e-9 or sum(d.values()) == 0.0
    assert all("importance" not in (f["hp_1y"] or {}) for f in meta["folds"])
