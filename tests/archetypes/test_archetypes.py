from datetime import date

import pytest
from _sim import assert_valid, make_bars, simulate

from ttm.archetypes import (
    ARCHETYPES,
    BuyAndHold,
    BuyHoldParams,
    DCAParams,
    DispositionParams,
    DispositionSeller,
    DollarCostAverager,
    MomentumChaser,
    MomentumParams,
    NewsParams,
    NewsReactor,
)

N = 320


def universe():
    return {
        "UP": make_bars("UP", N, 0.002, seed=1),
        "FLAT": make_bars("FLAT", N, 0.0, seed=2),
        "DOWN": make_bars("DOWN", N, -0.001, seed=3),
        "MID": make_bars("MID", N, 0.0005, seed=4),
    }


def news_signal(sym, today):
    return 1.0 if (today.toordinal() // 20) % 2 == 0 else -1.0


def factories():
    return {
        "momentum": lambda: MomentumChaser(MomentumParams(lookback=60, skip=5,
                                                          rebalance_every=10)),
        "disposition": lambda: DispositionSeller(),
        "dca": lambda: DollarCostAverager(DCAParams(interval=5)),
        "buyhold": lambda: BuyAndHold(),
        "news": lambda: NewsReactor(news_signal),
    }


@pytest.mark.parametrize("name", list(factories()))
def test_valid_decisions_and_trades(name):
    full = universe()
    policy = factories()[name]()
    assert policy.name == name
    log, holdings, _ = simulate(policy, full)
    assert_valid(log, set(full))
    assert any(d.action == "buy" for _, ds in log for d in ds)
    assert all(q >= -1e-9 for q in holdings.values())


@pytest.mark.parametrize("name", list(factories()))
def test_deterministic(name):
    a = simulate(factories()[name](), universe())[0]
    b = simulate(factories()[name](), universe())[0]
    assert a == b


def test_buyhold_never_sells_and_seed_picks_subset():
    full = universe()
    log, _, _ = simulate(BuyAndHold(BuyHoldParams(n_names=2, seed=7)), full)
    assert not any(d.action == "sell" for _, ds in log for d in ds)
    picked = {d.symbol for _, ds in log for d in ds if d.action == "buy"}
    assert len(picked) == 2
    again = {d.symbol for _, ds in simulate(BuyAndHold(BuyHoldParams(n_names=2, seed=7)),
                                            full)[0] for d in ds if d.action == "buy"}
    assert picked == again


def test_dca_never_sells():
    log, _, _ = simulate(DollarCostAverager(DCAParams(interval=5)), universe())
    assert not any(d.action == "sell" for _, ds in log for d in ds)


def test_momentum_holds_the_winner_not_the_loser():
    full = {"UP": make_bars("UP", N, 0.004, vol=0.002, seed=1),
            "DOWN": make_bars("DOWN", N, -0.004, vol=0.002, seed=2)}
    p = MomentumParams(lookback=60, skip=5, top_frac=0.5, rebalance_every=10)
    _, holdings, _ = simulate(MomentumChaser(p), full)
    assert holdings.get("UP", 0) > 0
    assert holdings.get("DOWN", 0) == pytest.approx(0, abs=1e-9)


def test_disposition_sells_winner_before_loser():
    full = {"WIN": make_bars("WIN", 120, 0.01, vol=0.0, seed=1),
            "LOSE": make_bars("LOSE", 120, -0.004, vol=0.0, seed=2)}
    log, holdings, _ = simulate(DispositionSeller(DispositionParams(cooldown_days=10_000)),
                                full)
    first_sell = {}
    for day, ds in log:
        for d in ds:
            if d.action == "sell":
                first_sell.setdefault(d.symbol, day)
    assert "WIN" in first_sell
    # Loser is held (not sold) at least as long as the winner; here it is never sold.
    assert "LOSE" not in first_sell or first_sell["WIN"] < first_sell["LOSE"]
    assert holdings["LOSE"] > 0


def test_news_reactor_follows_signal_and_handles_nan():
    full = {"A": make_bars("A", 60, 0.0, seed=1)}
    buy = NewsReactor(lambda s, d: 1.0).decide(date(2020, 3, 2), {"A": full["A"][:30]},
                                               100_000.0, {})
    assert buy[0].action == "buy" and buy[0].weight == NewsParams().max_weight
    sell = NewsReactor(lambda s, d: -1.0).decide(date(2020, 3, 2), {"A": full["A"][:30]},
                                                 0.0, {"A": 10.0})
    assert sell[0].action == "sell" and sell[0].weight == 0.0
    nan = NewsReactor(lambda s, d: float("nan")).decide(date(2020, 3, 2),
                                                        {"A": full["A"][:30]}, 1000.0, {})
    assert nan[0].action == "hold"


def test_grids_and_registry():
    assert set(ARCHETYPES) == {"momentum", "disposition", "dca", "buyhold", "news"}
    for params_cls, _ in ARCHETYPES.values():
        g = params_cls.grid()
        assert len(g) > 1 and len(set(g)) == len(g)
        assert all(isinstance(x, params_cls) for x in g)
