import time
from datetime import date, timedelta

import numpy as np
import pytest

from ttm.contracts import Bar, Decision
from ttm.engine import FeeModel, load_fees, run

D0 = date(2000, 1, 3)
ZERO = FeeModel.zero()


def series(symbol, opens, closes=None, lag=0, delisted_on=None, start=D0, skip=()):
    closes = opens if closes is None else closes
    out = []
    for t, (o, c) in enumerate(zip(opens, closes, strict=True)):
        if t in skip:
            continue
        day = start + timedelta(days=t)
        out.append(Bar(symbol, day, o, max(o, c), min(o, c), c, 1000.0,
                       day + timedelta(days=lag), delisted_on))
    return out


class BuyOnce:
    """Buy given weights on the first day, then hold forever."""
    name = "buy_once"

    def __init__(self, weights):
        self.weights = weights
        self.done = False

    def decide(self, today, history, cash, holdings):
        if self.done:
            return []
        self.done = True
        return [Decision(s, today, "buy", w) for s, w in self.weights.items()]


# (1) the policy never sees a bar with as_of > today
def test_spy_policy_never_sees_future():
    n = 30
    prices = [100.0 + t for t in range(n)]
    bars = {"NOW": series("NOW", prices), "LAG": series("LAG", prices, lag=3)}
    seen_days = []

    class Spy:
        name = "spy"

        def decide(self, today, history, cash, holdings):
            for sym, hist in history.items():
                for b in hist:
                    assert b.as_of <= today, f"{sym} bar as_of {b.as_of} seen on {today}"
                assert hist[-1].as_of <= today
                assert all(b.as_of <= today for b in hist[:])
            # bars published 3 days late must not show up before then
            if "LAG" in history:
                assert history["LAG"][-1].day <= today - timedelta(days=3)
            else:
                assert today < D0 + timedelta(days=3)
            seen_days.append(today)
            return []

    run(Spy(), bars, D0, D0 + timedelta(days=n - 1), 1000.0, ZERO)
    assert len(seen_days) == n


def test_delisting_date_hidden_until_it_happens():
    # load_bars(as_of=end) stamps delisted_on on every bar of a name delisted by `end`;
    # the policy must not learn a future delisting from those stamps.
    gone = D0 + timedelta(days=4)
    bars = {"DEAD": series("DEAD", [50.0] * 4, delisted_on=gone),
            "LIVE": series("LIVE", [10.0] * 8)}
    seen = []

    class Spy:
        name = "spy"

        def decide(self, today, history, cash, holdings):
            for hist in history.values():
                for b in hist:
                    assert b.delisted_on is None or b.delisted_on <= today, (
                        f"{b.symbol} delisting {b.delisted_on} visible on {today}")
            seen.append(today)
            return []

    run(Spy(), bars, D0, D0 + timedelta(days=7), 1000.0, ZERO)
    assert len(seen) == 8


def test_history_view_is_read_only_and_bounded():
    bars = {"X": series("X", [1.0, 2.0, 3.0, 4.0])}
    views = []

    class Grab:
        name = "grab"

        def decide(self, today, history, cash, holdings):
            views.append((today, history["X"]))
            return []

    run(Grab(), bars, D0, D0 + timedelta(days=3), 1.0, ZERO)
    first_day, first = views[0]
    assert len(first) == 1
    with pytest.raises(IndexError):
        first[1]
    assert first[-1].day == first_day
    with pytest.raises(TypeError):
        first[0] = None


# (2) fee arithmetic inside a run matches hand-computed config values
def test_run_charges_config_fees():
    fees = load_fees()
    # buy 100,000 worth at 100.00, sell it back at 100.00
    bars = {"X": series("X", [100.0] * 4)}

    class RoundTrip:
        name = "rt"

        def decide(self, today, history, cash, holdings):
            if today == D0:
                return [Decision("X", today, "buy", 0.5)]
            if today == D0 + timedelta(days=1):
                return [Decision("X", today, "sell", 0.0)]
            return []

    res = run(RoundTrip(), bars, D0, D0 + timedelta(days=3), 200_000.0, fees)
    buy, sell = res.trades
    assert buy.qty * buy.price == pytest.approx(100_000.0)
    assert buy.fees == pytest.approx(295.0)   # 250 + 30 + 5 + 10
    assert sell.fees == pytest.approx(395.0)  # + 100 sales tax
    assert res.final_value == pytest.approx(200_000.0 - 295.0 - 395.0)


# (3) orders fill at the NEXT bar's open, never on the decision bar
def test_next_open_execution():
    opens = [10.0, 11.0, 12.0, 13.0, 14.0]
    closes = [10.5, 11.5, 12.5, 13.5, 14.5]
    bars = {"A": series("A", opens, closes),
            # B has no bar on day 1, so its order waits for day 2
            "B": series("B", opens, closes, skip={1})}
    res = run(BuyOnce({"A": 0.5, "B": 0.5}), bars, D0, D0 + timedelta(days=4), 1000.0, ZERO)
    by_sym = {t.symbol: t for t in res.trades}
    assert by_sym["A"].day == D0 + timedelta(days=1) and by_sym["A"].price == 11.0
    assert by_sym["B"].day == D0 + timedelta(days=2) and by_sym["B"].price == 12.0
    assert res.equity[0] == 1000.0  # nothing filled on the decision day
    assert all(t.day > D0 for t in res.trades)


class SellAll:
    name = "sell_all"

    def __init__(self):
        self.t = 0

    def decide(self, today, history, cash, holdings):
        self.t += 1
        if self.t == 1:
            return [Decision("A", today, "buy", 1.0)]
        return [Decision("A", today, "sell", 0.0)] if self.t == 3 and holdings else []


def test_sell_with_fees_above_proceeds_never_overdraws_cash():
    fees = FeeModel(0.0, 20.0, 0.0, 0.0, 0.0, 0.0)  # flat 20 PHP minimum commission
    # buy all-in at 100, price then collapses so the position is worth < 20 PHP
    bars = {"A": series("A", [100.0, 100.0, 1.0, 1.0, 1.0])}
    res = run(SellAll(), bars, D0, D0 + timedelta(days=4), 1000.0, fees)
    assert (res.cash >= 0.0).all()
    assert [(x.side, x.reason) for x in res.skipped] == [("sell", "fees_exceed_proceeds")]
    assert [t.side for t in res.trades] == ["buy"]


def test_delisting_liquidation_with_fees_above_proceeds_never_overdraws_cash():
    fees = FeeModel(0.0, 20.0, 0.0, 0.0, 0.0, 0.0)  # flat 20 PHP minimum commission
    gone = D0 + timedelta(days=3)
    # all-in at 100, collapses to 1 (position worth 10 PHP < 20 PHP fee), then delists
    bars = {"A": series("A", [100.0, 100.0, 1.0, 1.0], delisted_on=gone)}
    res = run(BuyOnce({"A": 1.0}), bars, D0, gone, 1000.0, fees)
    forced = [t for t in res.trades if t.reason == "delisted"]
    assert len(forced) == 1 and forced[0].fees < 20.0
    assert (res.cash >= 0.0).all()


def test_no_trade_band_skips_small_orders_but_not_full_exit():
    fees = FeeModel(0.0025, 20.0, 0.12, 0.0, 0.0, 0.0, min_order_value=5000.0)

    class P:
        name = "p"
        t = 0

        def decide(self, today, history, cash, holdings):
            self.t += 1
            return {1: [Decision("A", today, "buy", 0.9)],
                    2: [Decision("A", today, "buy", 0.91)],   # +1% of 100k = 1000 < band
                    3: [Decision("A", today, "sell", 0.895)],  # trim 1000 < band
                    4: [Decision("A", today, "sell", 0.0)]}.get(self.t, [])

    bars = {"A": series("A", [10.0] * 8)}
    res = run(P(), bars, D0, D0 + timedelta(days=7), 100_000.0, fees)
    assert [t.side for t in res.trades] == ["buy", "sell"]
    assert [x.reason for x in res.skipped] == ["below_min_order_value"] * 2
    assert load_fees().min_order_value == 5000.0


def test_no_trade_band_exempts_full_exit_of_small_position():
    fees = FeeModel(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, min_order_value=5000.0)

    class P:
        name = "p"
        t = 0

        def decide(self, today, history, cash, holdings):
            self.t += 1
            return {1: [Decision("A", today, "buy", 0.9)],
                    3: [Decision("A", today, "sell", 0.0)]}.get(self.t, [])

    # 9000 bought at 10, price falls to 1: the full exit is worth 900, below the band
    bars = {"A": series("A", [10.0, 10.0, 1.0, 1.0, 1.0, 1.0])}
    res = run(P(), bars, D0, D0 + timedelta(days=5), 10_000.0, fees)
    assert [t.side for t in res.trades] == ["buy", "sell"]
    assert res.trades[1].qty * res.trades[1].price < 5000.0 and not res.skipped


# (4) delisted names are force-liquidated at their last bar's close
def test_forced_liquidation_on_delisting():
    fees = load_fees()
    gone = D0 + timedelta(days=4)
    bars = {"DEAD": series("DEAD", [50.0, 50.0, 40.0, 30.0, 20.0], delisted_on=gone),
            "LIVE": series("LIVE", [10.0] * 8)}

    class KeepBuyingDead:
        name = "kb"

        def decide(self, today, history, cash, holdings):
            return [Decision("DEAD", today, "buy", 1.0)]

    res = run(KeepBuyingDead(), bars, D0, D0 + timedelta(days=7), 100_000.0, fees)
    forced = [t for t in res.trades if t.reason == "delisted"]
    assert len(forced) == 1
    f = forced[0]
    assert f.day == gone and f.price == 20.0 and f.side == "sell"
    buy = res.trades[0]
    assert f.qty == pytest.approx(buy.qty)
    assert f.fees == pytest.approx(fees.total(f.qty * 20.0, "sell"))
    # after delisting: all cash, no further trades in DEAD, equity flat
    assert all(t.day <= gone for t in res.trades if t.symbol == "DEAD")
    after = np.array(res.days) > gone
    assert np.allclose(res.equity[after], res.cash[after])
    assert np.allclose(res.equity[after], res.final_value)


# (5) buy-and-hold on a geometric series matches the closed form
@pytest.mark.parametrize("use_fees", [False, True])
def test_buy_and_hold_closed_form(use_fees):
    fees = load_fees() if use_fees else ZERO
    n, p0, g, cash = 500, 100.0, 1.001, 1_000_000.0
    prices = [p0 * g**t for t in range(n)]
    bars = {"X": series("X", prices)}
    res = run(BuyOnce({"X": 1.0}), bars, D0, D0 + timedelta(days=n - 1), cash, fees)
    # fill at p_1 with all cash: gross V = cash / (1 + c(1+vat) + pse + sccp)
    v = cash / (1 + fees.commission_rate * (1 + fees.vat_rate)
                + fees.pse_fee_rate + fees.sccp_fee_rate)
    expected = v * g ** (n - 2)  # (V / p_1) * p_{n-1}
    assert res.final_value == pytest.approx(expected, rel=1e-12)
    t = np.arange(1, n)
    assert np.allclose(res.equity[1:], v * g ** (t - 1), rtol=1e-12)
    assert res.equity_frame().height == n
    assert res.trades_frame().height == 1


def test_rejects_short_or_leverage():
    bars = {"X": series("X", [1.0, 1.0])}
    with pytest.raises(ValueError):
        run(BuyOnce({"X": 1.5}), bars, D0, D0 + timedelta(days=1), 1.0, ZERO)


# performance target: 25 years x 30 symbols buy-and-hold in under 5 s
def test_perf_25y_30_symbols():
    n_days, n_sym = 25 * 252, 30
    rng = np.random.default_rng(0)
    paths = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_days, n_sym)), axis=0))
    bars = {f"S{k:02d}": series(f"S{k:02d}", paths[:, k].tolist()) for k in range(n_sym)}
    policy = BuyOnce({s: 1.0 / n_sym for s in bars})
    t0 = time.perf_counter()
    res = run(policy, bars, D0, D0 + timedelta(days=n_days), 1e6, load_fees())
    elapsed = time.perf_counter() - t0
    print(f"perf: {elapsed:.2f}s for {n_days} days x {n_sym} symbols")
    assert len(res.trades) == n_sym
    assert elapsed < 5.0
