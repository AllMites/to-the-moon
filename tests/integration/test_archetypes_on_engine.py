"""All five archetypes through the real engine on the data fixture, about three years."""
from datetime import date

import numpy as np
import pytest

from ttm.archetypes import (
    BuyAndHold,
    DispositionSeller,
    DollarCostAverager,
    MomentumChaser,
    MomentumParams,
    NewsReactor,
)
from ttm.data import fixtures, load_bars
from ttm.engine import load_fees, run

# Window covers the AAA bar correction (2014-05) and DDD's delisting (2015-03-31).
START, END = date(2013, 1, 2), date(2015, 12, 31)
CASH = 1_000_000.0


def news_signal(sym: str, today: date) -> float:
    """Deterministic stand-in signal, a function of the decision day only."""
    return 1.0 if (today.toordinal() // 30 + len(sym)) % 3 == 0 else -1.0


FACTORIES = {
    "momentum": lambda: MomentumChaser(MomentumParams(lookback=63, skip=0, rebalance_every=21)),
    "disposition": DispositionSeller,
    "dca": DollarCostAverager,
    "buyhold": BuyAndHold,
    "news": lambda: NewsReactor(news_signal),
}


class Spy:
    """Wraps a policy; fails on any future bar or future delisting it is shown."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.calls = 0

    def decide(self, today, history, cash, holdings):
        self.calls += 1
        assert cash >= -1e-6, f"negative cash {cash} on {today}"
        for sym, hist in history.items():
            for b in hist:
                assert b.as_of <= today and b.day <= today, f"{sym} {b.day} seen on {today}"
                assert b.delisted_on is None or b.delisted_on <= today
        for sym, qty in holdings.items():
            assert qty > 0 and sym in history
        return self.inner.decide(today, history, cash, holdings)


@pytest.fixture(scope="module")
def bars(tmp_path_factory):
    root = fixtures.build(tmp_path_factory.mktemp("fixture"))
    out = load_bars(None, START, END, root=root)
    out.pop("PSEI")  # index level, not tradable
    return out


def _run(name, bars):
    spy = Spy(FACTORIES[name]())
    return spy, run(spy, bars, START, END, CASH, load_fees())


@pytest.mark.parametrize("name", list(FACTORIES))
def test_archetype_runs_sane(name, bars):
    spy, res = _run(name, bars)
    n = len(res.days)
    assert n > 700 and spy.calls == n
    assert np.all(np.isfinite(res.equity)) and np.all(res.equity > 0)
    assert res.cash.min() >= -1e-6
    policy_trades = [t for t in res.trades if t.reason == "policy"]
    assert policy_trades, f"{name} never traded"
    assert all(START < t.day <= END for t in res.trades)  # never fills on day one's decision
    # nobody trades a name after it is delisted
    for t in res.trades:
        if t.symbol == "DDD":
            assert t.day < fixtures.DELISTED["DDD"]
    # equity identity: final equity equals the last equity mark
    assert res.final_value == pytest.approx(res.equity[-1])
    # fees are never negative and every fill is at a positive price
    assert all(t.fees >= 0 and t.price > 0 and t.qty > 0 for t in res.trades)


@pytest.mark.parametrize("name", list(FACTORIES))
def test_archetype_run_is_deterministic(name, bars):
    _, a = _run(name, bars)
    _, b = _run(name, bars)
    assert np.array_equal(a.equity, b.equity)
    assert a.trades == b.trades
