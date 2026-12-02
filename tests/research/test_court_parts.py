"""Builder, simulator, statistics and registry, piece by piece."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from _synth import EdgeSignal, make_panel

from ttm.research import build, registry, sim, stats
from ttm.research.contracts import BuildSpec


@pytest.fixture(scope="module")
def panel():
    return make_panel(600, 40, seed=7, edge=0.001)


@pytest.fixture(scope="module")
def scores(panel):
    return EdgeSignal().scores(panel)


# ---- build -------------------------------------------------------------------------

def test_weights_shape_rule_and_count(panel, scores):
    spec = BuildSpec(max_weight=1.0, max_adv_frac=1.0)
    w = build.weights(scores, panel, spec)
    elig = build.eligible(scores, panel, spec)
    t0 = int(np.flatnonzero(elig.sum(1) >= spec.min_names)[0])
    k = max(math.ceil(spec.top_frac * elig[t0].sum()), spec.min_names)
    assert (w[t0] > 0).sum() == k
    np.testing.assert_allclose(w[t0][w[t0] > 0], 1.0 / k)
    # Held names are the top scores among eligible ones.
    held = np.flatnonzero(w[t0] > 0)
    rest = np.flatnonzero(elig[t0] & (w[t0] == 0))
    assert scores[t0, held].min() >= scores[t0, rest].max()
    # Unchanged between rebalances, changes on rebalance rows.
    np.testing.assert_array_equal(w[t0 + 1], w[t0])
    assert not np.array_equal(w[t0 + spec.rebalance_every * 5], w[t0])


def test_weights_use_no_future_rows(panel, scores):
    w = build.weights(scores, panel)
    for t in (30, 199, 377, 598):
        part = build.weights(scores[:t + 1], panel.upto(t))
        np.testing.assert_array_equal(part, w[:t + 1])


def test_caps_bind_and_cut_goes_to_cash(panel, scores):
    # Capacity: 5% of med_value / capital. With capital 1e9 every cap is tiny.
    big = BuildSpec(capital=1e9)
    w = build.weights(scores, panel, big)
    cap = big.max_adv_frac * panel.med_value / big.capital
    on = w > 0
    np.testing.assert_allclose(w[on], np.minimum(cap[on], big.max_weight))
    assert w.sum(axis=1).max() < 0.5
    # max_weight: 5 names at most 0.15 each leaves 25% in cash.
    few = BuildSpec(top_frac=0.01, min_names=5, max_weight=0.15, max_adv_frac=1.0)
    w = build.weights(scores, panel, few)
    live = w.sum(axis=1) > 0
    np.testing.assert_allclose(w[live].sum(axis=1), 0.75)


def test_delisted_name_goes_to_zero_until_next_rebalance(panel, scores):
    w = build.weights(scores, panel)
    t0 = int(np.flatnonzero(w.sum(1) > 0)[0])
    victim = int(np.flatnonzero(w[t0] > 0)[0])
    listed = panel.listed.copy()
    listed[t0 + 3:, victim] = False
    p2 = replace(panel, listed=listed)
    w2 = build.weights(scores, p2)
    assert w2[t0 + 2, victim] > 0 and (w2[t0 + 3:, victim] == 0).all()
    np.testing.assert_array_equal(np.delete(w2[t0 + 3], victim), np.delete(w[t0 + 3], victim))


def test_illiquid_or_unscored_names_never_held(panel, scores):
    s = scores.copy()
    s[:, 0] = np.nan
    w = build.weights(s, panel)
    assert (w[:, 0] == 0).all()
    low = panel.med_value[0] < BuildSpec().min_med_value
    assert low.any() and (w[:, low] == 0).all()


# ---- sim ---------------------------------------------------------------------------

def test_trade_timing_and_drift():
    p = make_panel(10, 2, seed=1)
    oret = np.zeros((10, 2))
    oret[:, 0] = 0.10
    p = replace(p, oret=oret, bench_ret=np.zeros(10))
    target = np.zeros((10, 2))
    target[3:, 0] = 0.5                              # set at close 3, traded at open 4
    r = sim.run(p, target, cost_fn=sim.zero_cost)
    assert r.start == 5
    np.testing.assert_array_equal(r.net[:5], 0.0)
    np.testing.assert_allclose(r.gross[5], 0.05)    # half in a +10% name, half cash
    v1 = 0.5 * 1.1
    np.testing.assert_allclose(r.held[6, 0], v1 / (v1 + 0.5))   # drifted, not reset
    np.testing.assert_allclose(r.gross[6], (0.5 * 1.21 + 0.5) / (0.55 + 0.5) - 1)


def test_sim_uses_no_future_targets(panel, scores):
    w = build.weights(scores, panel)
    base = sim.run(panel, w)
    k = 300
    w2 = w.copy()
    w2[k:] = np.roll(w2[k:], 7, axis=1)              # change every target from row k on
    alt = sim.run(panel, w2)
    np.testing.assert_array_equal(alt.net[:k + 1], base.net[:k + 1])
    assert not np.array_equal(alt.net[k + 2:], base.net[k + 2:])


def test_costs_lower_returns(panel, scores):
    w = build.weights(scores, panel)
    free = sim.run(panel, w, cost_fn=sim.zero_cost)
    paid = sim.run(panel, w)
    np.testing.assert_allclose(free.net, free.gross)
    np.testing.assert_allclose(paid.gross, free.gross)
    assert paid.net.sum() < free.net.sum()
    assert (paid.cost >= 0).all() and paid.cost.sum() > 0
    assert paid.turnover > 0
    wide = sim.run(replace(panel, spread=panel.spread * 4), w)
    assert wide.net.sum() < paid.net.sum()


def test_default_cost_reads_fees_config():
    f = sim.default_cost_fn()
    sp = np.array([0.02])
    buy, sell = f("buy", sp)[0], f("sell", sp)[0]
    from ttm.engine.fees import load_fees
    m = load_fees()
    assert buy == pytest.approx(m.commission_rate * (1 + m.vat_rate) + m.pse_fee_rate
                                + m.sccp_fee_rate + 0.01)
    assert sell - buy == pytest.approx(m.sales_tax_rate)


def test_nan_return_on_held_name_counts_as_zero(panel, scores):
    w = build.weights(scores, panel)
    oret = panel.oret.copy()
    oret[200:, :] = np.nan
    r = sim.run(replace(panel, oret=oret), w, cost_fn=sim.zero_cost)
    assert np.isfinite(r.net).all()
    np.testing.assert_array_equal(r.gross[200:], 0.0)


def test_sim_is_fast_on_real_size_panel():
    import time
    p = make_panel(3100, 310, seed=3)
    w = build.weights(EdgeSignal().scores(p), p)
    t = time.perf_counter()
    sim.run(p, w)
    assert time.perf_counter() - t < 2.0


# ---- stats -------------------------------------------------------------------------

def test_sharpe_and_drawdown():
    x = np.array([0.01, -0.005] * 100)
    assert stats.sharpe(x) == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252))
    assert stats.max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(0.5)
    assert stats.subperiods_positive([1, 1, -1, 1, -1, -1, 1, 1]) == 2


def test_deflated_sharpe_falls_with_more_trials():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0008, 0.01, 1500)
    ps = [stats.deflated_sharpe(x, n, 0.25) for n in (1, 10, 100, 1000)]
    assert ps == sorted(ps, reverse=True)
    assert ps[0] == pytest.approx(stats.deflated_sharpe(x, 1, 0.0))
    # n = 1 reduces to the probabilistic Sharpe ratio; noise sits near 0.5 on average.
    noise = [stats.deflated_sharpe(rng.normal(0, 0.01, 1500), 1, 0.0) for _ in range(400)]
    assert 0.4 < np.mean(noise) < 0.6
    assert np.mean(np.array(noise) >= 0.95) < 0.09


def test_pbo_noise_vs_real_skill():
    # One noise sample gives a noisy PBO (all splits share the data); average a few.
    samples = [np.random.default_rng(s).normal(0, 0.01, (1600, 30)) for s in range(8)]
    assert 0.3 < np.mean([stats.pbo(m) for m in samples]) < 0.7
    skill = samples[0].copy()
    skill[:, 0] += 0.004                             # one trial is truly better everywhere
    assert stats.pbo(skill) < 0.05


def test_bootstrap_ci_covers_mean():
    rng = np.random.default_rng(2)
    x = rng.normal(0.0004, 0.01, 1500)
    lo, hi = stats.stationary_bootstrap_ci(x)
    assert lo < x.mean() * 252 < hi
    assert hi - lo > 0.05


# ---- registry ----------------------------------------------------------------------

def _reg(root, verdict=None, **kw):
    args = {"family": "f", "name": "n", "params": {"a": 1}, "spec": {"s": 2},
            "start": "2012-01-02", "end": "2017-01-01", "purpose": "research", "idea": None,
            "verdict": verdict or {"sharpe": 1.0}, "excess": np.arange(5.0), "root": root}
    return registry.register(**(args | kw))


def test_registry_idempotent_and_append_only(tmp_path):
    tid = _reg(tmp_path)
    js = registry.trials_dir(tmp_path) / f"{tid}.json"
    before = js.read_bytes()
    assert _reg(tmp_path, verdict={"sharpe": 9.9}, excess=np.zeros(5)) == tid
    assert js.read_bytes() == before                  # never rewritten
    np.testing.assert_array_equal(registry.returns_matrix([tid], tmp_path)[:, 0],
                                  np.arange(5.0))
    assert registry.count(tmp_path) == 1
    other = _reg(tmp_path, params={"a": 2})
    assert other != tid and registry.count(tmp_path) == 2
    assert registry.sharpes(tmp_path) == [1.0, 1.0]
    assert registry.get(tid, tmp_path).params == {"a": 1}
    assert json.loads(before)["trial_id"] == tid


def test_trial_id_is_stable_and_order_free():
    a = registry.trial_id("f", "n", {"x": 1, "y": 2}, {"s": 1}, "a", "b")
    b = registry.trial_id("f", "n", {"y": 2, "x": 1}, {"s": 1}, "a", "b")
    assert a == b and len(a) == 40
    assert a != registry.trial_id("f", "n", {"x": 1, "y": 2}, {"s": 1}, "a", "c")


# ---- timing and cost, hand-computed (review) ---------------------------------------

def test_hand_computed_round_trip_with_costs():
    """8 rows, 1 name. Target 1.0 set at close 2 (bought at open 3), 0 set at close 5
    (sold at open 6). The book may earn oret[4], oret[5], oret[6] and nothing else.
    Buy cost uses spread[2], sell cost uses spread[5] plus sales tax."""
    from ttm.engine.fees import load_fees
    p = make_panel(8, 1, seed=0)
    oret = np.array([[np.nan], [0.50], [0.40], [0.30], [0.02], [-0.03], [0.05], [0.70]])
    spread = np.array([[0.9], [0.9], [0.010], [0.9], [0.9], [0.030], [0.9], [0.9]])
    p = replace(p, oret=oret, spread=spread, bench_ret=np.zeros(8))
    target = np.zeros((8, 1))
    target[2:5, 0] = 1.0
    r = sim.run(p, target)

    f = load_fees()
    base = f.commission_rate * (1 + f.vat_rate) + f.pse_fee_rate + f.sccp_fee_rate
    c_buy = base + 0.5 * 0.010
    c_sell = base + f.sales_tax_rate + 0.5 * 0.030
    want = np.zeros(8)
    want[4] = 1.02 * (1 - c_buy) - 1
    want[5] = -0.03
    want[6] = 0.05
    want[7] = -c_sell                                 # cash after the sale; +70% not earned
    np.testing.assert_allclose(r.net, want, rtol=0, atol=1e-15)
    np.testing.assert_allclose(r.cost, [0, 0, 0, 0, c_buy, 0, 0, c_sell], atol=1e-15)
    assert r.start == 4
    # One-way turnover: (1 bought + 1 sold) / 2 over (8 - 4) / 252 years.
    assert r.turnover == pytest.approx(1.0 / (4 / 252))


def test_realized_return_peek_earns_nothing_extra(tmp_path):
    """Scores at row t = oret[t+1], the open-to-open return ending at the open the book
    trades at. The timing rule says the book cannot earn it, so before costs it makes no
    excess; scoring with oret[t+2] (what the book does earn) makes a fortune."""
    from _synth import PeekSignal
    p = make_panel(seed=1)
    spec = BuildSpec(rebalance_every=1)
    out = {}
    for ahead in (1, 2):
        w = build.weights(PeekSignal(ahead=ahead).scores(p), p, spec)
        r = sim.run(p, w, spec, cost_fn=sim.zero_cost)
        out[ahead] = stats.ann_mean(r.excess[r.start:])
    assert abs(out[1]) < 0.1                         # ~3 standard errors of pure noise
    assert out[2] > 2.0
