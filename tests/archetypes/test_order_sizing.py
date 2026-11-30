"""Order-size and rebalance-band fixes from the first real run (decisions 12, 23)."""
import pytest
from _sim import make_bars

from ttm.archetypes import (
    BuyAndHold,
    DCAParams,
    DispositionParams,
    DispositionSeller,
    DollarCostAverager,
    MomentumChaser,
    MomentumParams,
    NewsParams,
    NewsReactor,
)
from ttm.archetypes._common import resolve_min_order
from ttm.contracts import Bar
from ttm.engine import load_fees, run

N = 320
CASH = 1_000_000.0


def universe(n_names=4):
    return {f"S{i}": make_bars(f"S{i}", N, 0.0005 * i, seed=i) for i in range(n_names)}


def run_engine(policy, full=None, cash=CASH):
    full = full or universe()
    days = sorted({b.day for bars in full.values() for b in bars})
    return run(policy, full, days[0], days[-1], cash, load_fees())


def test_min_order_comes_from_engine_config():
    assert resolve_min_order() == load_fees().min_order_value == 5000.0
    assert resolve_min_order(123.0) == 123.0


def test_dca_default_contribution_is_at_least_min_order():
    assert DCAParams().contribution >= resolve_min_order()
    assert all(p.contribution >= resolve_min_order() for p in DCAParams.grid())
    assert len({p.contribution for p in DCAParams.grid()}) > 1


def test_dca_orders_never_below_min_even_with_many_names():
    full = universe(30)  # 10,000 / 30 names would be ~333 PHP each if split naively
    mv = resolve_min_order()
    hist = {s: b[:1] for s, b in full.items()}
    decs = DollarCostAverager().decide(hist["S0"][0].day, hist, CASH, {})
    buys = [d for d in decs if d.action == "buy"]
    assert buys and all(d.weight * CASH >= mv - 1e-6 for d in buys)
    assert sum(d.weight for d in buys) * CASH == pytest.approx(10_000.0)


def test_dca_contribution_below_min_is_raised_to_min():
    full = universe(1)
    hist = {s: b[:1] for s, b in full.items()}
    dec = DollarCostAverager(DCAParams(contribution=100.0)).decide(
        hist["S0"][0].day, hist, CASH, {})[0]
    assert dec.action == "buy"
    assert resolve_min_order() <= dec.weight * CASH <= resolve_min_order() * 1.2


def test_dca_executes_through_engine():
    res = run_engine(DollarCostAverager())
    assert not [s for s in res.skipped if s.reason == "below_min_order_value"]
    assert len(res.trades) >= 10
    assert all(t.qty * t.price >= resolve_min_order() - 1e-6 for t in res.trades)


def test_buyhold_buys_once_and_holds_through_engine():
    res = run_engine(BuyAndHold())
    assert 1 <= len(res.trades) <= 4
    assert {t.day for t in res.trades} == {res.trades[0].day}
    assert all(t.side == "buy" for t in res.trades)
    assert not res.skipped


def test_buyhold_caps_names_to_what_min_order_allows():
    res = run_engine(BuyAndHold(), universe(30), cash=50_000.0)  # only 10 orders >= 5,000 fit
    assert 1 <= len(res.trades) <= 10 and not res.skipped


def test_executed_trade_counts_dca_plentiful_buyhold_few():
    dca = len(run_engine(DollarCostAverager(DCAParams(interval=5))).trades)
    bh = len(run_engine(BuyAndHold()).trades)
    assert dca >= 50 and bh <= 4 and dca > 10 * bh


@pytest.mark.parametrize("make", [
    lambda: MomentumChaser(MomentumParams(lookback=60, skip=5, rebalance_every=10)),
    lambda: DispositionSeller(),
    lambda: NewsReactor(lambda s, d: 1.0 if (d.toordinal() // 20) % 2 == 0 else -1.0),
])
def test_no_orders_skipped_for_size_through_engine(make):
    res = run_engine(make())
    assert not [s for s in res.skipped if s.reason == "below_min_order_value"]


def test_rebalance_band_holds_inside_tolerance_and_trades_outside():
    pol = NewsReactor(lambda s, d: 1.0, NewsParams(max_weight=0.25, tolerance=0.15))
    bars = make_bars("A", 30, 0.0)
    px = bars[-1].close
    # 0.23 vs target 0.25 is an 8% shortfall: inside the 15% band -> hold
    inside = pol.decide(bars[-1].day, {"A": bars}, 77_000.0, {"A": 23_000.0 / px})[0]
    assert inside.action == "hold"
    # 0.15 vs 0.25 is a 40% shortfall -> buy
    outside = pol.decide(bars[-1].day, {"A": bars}, 85_000.0, {"A": 15_000.0 / px})[0]
    assert outside.action == "buy" and outside.weight == 0.25


def test_rebalance_skips_orders_below_min_but_allows_full_exit():
    pol = NewsReactor(lambda s, d: 1.0, NewsParams(max_weight=0.25, tolerance=0.0))
    bars = make_bars("A", 30, 0.0)
    px = bars[-1].close
    # tiny portfolio: a top-up of 0.01 * 10,000 = 100 PHP is below the minimum -> hold
    d = pol.decide(bars[-1].day, {"A": bars}, 7_600.0, {"A": 2_400.0 / px})[0]
    assert d.action == "hold"
    # full exit of a sub-minimum position is still emitted
    ex = NewsReactor(lambda s, d: -1.0).decide(bars[-1].day, {"A": bars}, 0.0, {"A": 10.0})[0]
    assert ex.action == "sell" and ex.weight == 0.0


def test_disposition_skips_nonpositive_or_nonfinite_price():
    bars = make_bars("Z", 30, 0.0)
    last = bars[-1]
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        broke = [*bars[:-1], Bar(last.symbol, last.day, bad, bad, bad, bad, 1.0, last.as_of)]
        pol = DispositionSeller()
        assert pol.decide(last.day, {"Z": broke}, 0.0, {"Z": 10.0}) == []  # no crash
        assert "Z" not in pol._entry
        ok = pol.decide(last.day, {"Z": bars}, 0.0, {"Z": 10.0})  # recovers on a valid quote
        assert ok and ok[0].action == "hold"


def test_disposition_bad_stored_entry_does_not_crash():
    bars = make_bars("Z", 30, 0.0)
    pol = DispositionSeller(DispositionParams())
    pol._entry["Z"] = 0.0
    out = pol.decide(bars[-1].day, {"Z": bars}, 0.0, {"Z": 10.0})
    assert out[0].action == "hold"
    assert pol._entry["Z"] == bars[-1].close
