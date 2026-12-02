"""The portfolio book on synthetic panels and a temp registry. No network, no real data."""
from dataclasses import asdict

import numpy as np
import pytest
from _synth import EdgeSignal, MomentumSignal, make_panel

from ttm.research import book, registry, signals
from ttm.research.contracts import BuildSpec, Trial
from ttm.research.control import Book, Control, Portfolio, Run, Safety, Vault

SIGS = {"edge_z": EdgeSignal(), "mom_60": MomentumSignal()}


@pytest.fixture(autouse=True)
def synth_signals(monkeypatch):
    monkeypatch.setattr(signals, "resolve", lambda family, name, params: SIGS[name])


@pytest.fixture(scope="module")
def panel():
    return make_panel(t=600, n=40, seed=3, edge=0.001)


def ctl(strategies=(), capital=500_000.0, max_weight=0.15, max_adv_frac=0.05) -> Control:
    return Control(run=Run(False),
                   portfolio=Portfolio(capital_php=capital, min_med_value=1_000_000.0,
                                       max_adv_frac=max_adv_frac, max_weight=max_weight,
                                       rebalance_every=21),
                   book=Book(tuple(strategies)), safety=Safety(False, 0.25, 0.15),
                   vault=Vault(False))


def trial(sig, passed=True, tid=None) -> Trial:
    return Trial(trial_id=tid or sig.name, family=sig.family, name=sig.name,
                 params=sig.params(), spec=asdict(BuildSpec()), start="2012-01-02",
                 end="2014-04-20", purpose="research", idea=None,
                 verdict={"passed": passed, "sharpe": 1.0}, created_at="2026-01-01T00:00:00")


TRIALS = [trial(SIGS["edge_z"]), trial(SIGS["mom_60"])]


def put(root, sig, passed) -> str:
    return registry.register(family=sig.family, name=sig.name, params=sig.params(),
                             spec=asdict(BuildSpec()), start="a", end="b", purpose="research",
                             idea=None, verdict={"passed": passed, "sharpe": 1.0},
                             excess=np.zeros(3), root=root)


def test_strategy_target_matches_build(panel):
    from ttm.research import build
    want = build.weights(SIGS["edge_z"].scores(panel), panel, BuildSpec())
    assert np.array_equal(book.strategy_target(TRIALS[0], panel), want)


def test_combine_row_t_ignores_later_rows(panel):
    full = book.combine(TRIALS, panel, ctl())
    for t in (100, 300, 450, 598):     # equal-share phase and inverse-vol phase
        part = book.combine(TRIALS, panel.upto(t), ctl())
        assert np.allclose(part[t], full[t], rtol=1e-12, atol=1e-15)


def test_inverse_vol_shares_after_warmup(panel):
    _, shares = book._combine(TRIALS, panel, ctl())
    assert np.allclose(shares.sum(axis=1), 1.0)
    assert np.allclose(shares[0], 0.5)
    assert not np.allclose(shares[-1], 0.5)


def test_caps_bind_and_remainder_is_cash(panel):
    c = ctl(max_weight=0.02)
    w = book.combine(TRIALS, panel, c)
    raw = book.combine(TRIALS, panel, ctl(max_weight=1.0, max_adv_frac=1.0))
    assert w.max() <= 0.02 + 1e-12
    cap = 0.05 * panel.med_value / 500_000.0
    assert np.all(w <= cap + 1e-12)
    assert raw.max() > 0.02
    assert np.all(w.sum(axis=1) <= raw.sum(axis=1) + 1e-12)
    assert w[-1].sum() < 1.0 - 0.1      # what the caps cut is not redistributed


def test_empty_book_is_zeros(panel):
    assert np.array_equal(book.combine([], panel, ctl()), np.zeros(panel.listed.shape))
    st = book.targets(panel, ctl(), root=None)
    assert st.strategies == [] and st.weights == {} and st.strategy_share == {}


def test_targets_reads_registry(panel, tmp_path):
    a, b = put(tmp_path, SIGS["edge_z"], True), put(tmp_path, SIGS["mom_60"], True)
    st = book.targets(panel, ctl([a, b]), root=tmp_path)
    assert st.strategies == [a, b]
    assert set(st.strategy_share) == {a, b}
    assert sum(st.strategy_share.values()) == pytest.approx(1.0)
    assert st.weights and all(v > 0 for v in st.weights.values())
    last = book.combine(book.load_trials([a, b], tmp_path), panel, ctl())[-1]
    assert sum(st.weights.values()) == pytest.approx(last.sum())


def test_targets_refuses_missing_or_failed(panel, tmp_path):
    bad = put(tmp_path, SIGS["mom_60"], False)
    with pytest.raises(book.BookError, match=bad):
        book.targets(panel, ctl([bad]), root=tmp_path)
    with pytest.raises(book.BookError, match="deadbeef"):
        book.targets(panel, ctl(["deadbeef"]), root=tmp_path)


def test_to_orders_hand_checked():
    # A: 0.2 * 1,000,000 / 33 = 6060.6 shares -> 6 lots of 1000 = 6000, buy 198,000.
    # B: 0.1 * 1,000,000 / 50 = 2000 shares; holds 1950; buy 50 = 2,500 PHP < 5,000: dropped.
    # C: no target, holds 100 at 20 = 2,000 PHP < 5,000 but a full exit: kept.
    # D: held but no close: skipped and carried.
    shares, orders, skipped = book.to_orders(
        weights={"A": 0.2, "B": 0.1},
        prev_shares={"B": 1950, "C": 100, "D": 500},
        close={"A": 33.0, "B": 50.0, "C": 20.0},
        board_lot={"A": 1000, "B": 10, "C": 10, "D": 100},
        equity_php=1_000_000.0, min_order_value=5_000.0)
    assert orders == [
        {"symbol": "C", "side": "sell", "shares": 100, "est_value": 2_000.0},
        {"symbol": "A", "side": "buy", "shares": 6000, "est_value": 198_000.0},
    ]
    assert shares == {"A": 6000, "B": 1950, "D": 500}
    assert skipped == ["D"]


def test_capacity_curve_more_cash_at_larger_capital(panel):
    curve = book.capacity_curve(TRIALS, panel, ctl())
    assert [c["capital_php"] for c in curve] == [100_000, 500_000, 5_000_000]
    cash = [c["cash_share"] for c in curve]
    assert cash[2] > cash[0] + 0.05
    assert all(set(c) == {"capital_php", "ann_excess", "sharpe", "cash_share"} for c in curve)


def test_register_book_adds_one_trial(panel, tmp_path):
    put(tmp_path, SIGS["edge_z"], True)
    before = registry.count(tmp_path)
    t = book.register_book(TRIALS, panel, ctl(), root=tmp_path)
    assert registry.count(tmp_path) == before + 1
    assert t.family == "book" and t.purpose == "research"
    assert t.params["strategies"] == sorted(x.trial_id for x in TRIALS)
    assert t.verdict["lookahead_ok"] is True
    assert {"sharpe", "deflated_sharpe_p", "passed", "extra"} <= set(t.verdict)
    assert t.verdict["extra"]["n_trials_at_judgement"] == before + 1
    book.register_book(TRIALS, panel, ctl(), root=tmp_path)     # same book: no new trial
    assert registry.count(tmp_path) == before + 1
