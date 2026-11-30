from __future__ import annotations

import dataclasses
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from ttm.contracts import Bar
from ttm.data import fixtures, store
from ttm.engine import FeeModel
from ttm.labels import (
    LabelConfig,
    benchmark_returns,
    drop_invalid_bars,
    label_decisions,
    label_pairs,
    stopped_trading_warnings,
)
from ttm.labels.outcome import add_years

PSE_FEES = FeeModel(commission_rate=0.0025, commission_minimum=20.0, vat_rate=0.12,
                    pse_fee_rate=0.00005, sccp_fee_rate=0.0001, sales_tax_rate=0.001)
ONE_Y = LabelConfig(horizons={"1y": 1})


def weekdays(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def series(sym: str, days: list[date], close_of, delisted_on: date | None = None) -> list[Bar]:
    """Bars whose open is the previous close (first open = first close)."""
    bars, prev = [], None
    for d in days:
        c = float(close_of(d))
        o = c if prev is None else prev
        bars.append(Bar(sym, d, o, max(o, c), min(o, c), c, 1000.0, d, delisted_on))
        prev = c
    return bars


DECISION = date(2010, 3, 1)  # Monday; entry is the open of 2010-03-02


def known_market(end: date = date(2012, 12, 31)) -> dict[str, list[Bar]]:
    days = weekdays(date(2010, 1, 4), end)

    def x(d):  # 100 through the decision day, 120 in between, 150 from Feb 2011
        return 100.0 if d <= DECISION else (150.0 if d >= date(2011, 2, 1) else 120.0)

    def idx(d):
        return 1000.0 if d <= DECISION else (1100.0 if d >= date(2011, 1, 1) else 1050.0)

    return {"X": series("X", days, x), "PSEI": series("PSEI", days, idx)}


def test_buy_and_hold_hand_computed_zero_fees():
    lab = label_pairs([("X", DECISION)], known_market(), FeeModel.zero(), ONE_Y).row(
        0, named=True)
    assert lab["entry_day"] == date(2010, 3, 2)
    assert lab["benchmark"] == "PSEI"
    assert lab["ret_1y"] == pytest.approx(0.5)     # open 100 -> close 150
    assert lab["bench_1y"] == pytest.approx(0.1)   # close 1000 -> close 1100
    assert lab["label_1y"] == pytest.approx(0.4)


def test_buy_and_hold_hand_computed_after_pse_fees():
    lab = label_pairs([("X", DECISION)], known_market(), PSE_FEES, ONE_Y).row(0, named=True)
    # buy 100,000: commission 250 + VAT 30 + PSE 5 + SCCP 10 = 295
    # sell 150,000: commission 375 + VAT 45 + PSE 7.5 + SCCP 15 + sales tax 150 = 592.5
    net = (150_000 - 592.5) / (100_000 + 295) - 1
    assert lab["ret_1y"] == pytest.approx(net)
    assert lab["label_1y"] == pytest.approx(net - 0.1)
    assert lab["label_1y"] < 0.4


def test_commission_minimum_bites_small_notional():
    cfg = LabelConfig(horizons={"1y": 1}, notional=1_000.0)
    lab = label_pairs([("X", DECISION)], known_market(), PSE_FEES, cfg).row(0, named=True)
    buy = 20 * 1.12 + 1_000 * 0.00015
    sell = 20 * 1.12 + 1_500 * (0.00015 + 0.001)
    assert lab["ret_1y"] == pytest.approx((1_500 - sell) / (1_000 + buy) - 1)


def test_fees_scale_with_traded_notional_per_decision():
    dec = pl.DataFrame({"symbol": ["X", "X", "X"], "day": [DECISION] * 3,
                        "notional": [1_000.0, 1_000_000.0, 0.0]})
    lab = label_decisions(dec, known_market(), PSE_FEES, ONE_Y)
    assert lab["notional"].to_list() == [1_000.0, 1_000_000.0, 0.0]  # row order kept

    def net(n):  # buy n at 100, sell at 150
        return (1.5 * n - PSE_FEES.total(1.5 * n, "sell")) / (n + PSE_FEES.total(n, "buy")) - 1

    assert lab["ret_1y"][0] == pytest.approx(net(1_000.0))
    assert lab["ret_1y"][1] == pytest.approx(net(1_000_000.0))
    assert lab["ret_1y"][0] < lab["ret_1y"][1]   # the commission minimum bites small trades
    assert lab["label_1y"][1] == pytest.approx(net(1_000_000.0) - 0.1)  # benchmark: no fees
    assert lab["label_1y"][2] is None            # nothing traded: no label
    # without a notional column every row trades LabelConfig.notional
    plain = label_decisions(dec.drop("notional"), known_market(), PSE_FEES, ONE_Y)
    assert plain["ret_1y"].to_list() == pytest.approx([net(100_000.0)] * 3)


def test_ten_year_null_past_data_end():
    bars = known_market(end=date(2015, 12, 31))
    lab = label_pairs([("X", DECISION), ("X", date(2014, 12, 1)), ("X", date(2015, 6, 1))],
                      bars, FeeModel.zero()).sort("day")
    assert lab["label_10y"].null_count() == 3      # data ends 2015: no 10y window fits
    assert lab["label_1y"].to_list()[:2] == pytest.approx([0.4, 0.0])
    assert lab["label_1y"][2] is None              # 2015-06 + 1y is past 2015-12-31


def test_ten_year_present_when_window_fits():
    bars = known_market(end=date(2020, 12, 31))
    lab = label_pairs([("X", DECISION), ("X", date(2010, 12, 31))], bars,
                      FeeModel.zero()).sort("day")
    assert lab["label_10y"][0] == pytest.approx(0.4)  # flat after 2011: same excess
    assert lab["label_10y"][1] is None                # entry 2011-01-03 + 10y > 2020-12-31


def test_no_bar_to_enter_on_is_null():
    lab = label_pairs([("X", date(2012, 12, 31))], known_market(), FeeModel.zero(), ONE_Y)
    assert lab["entry_day"][0] is None and lab["label_1y"][0] is None


def test_add_years_leap_day():
    assert add_years(date(2012, 2, 29), 1) == date(2013, 2, 28)


@pytest.fixture(scope="module")
def fixture_bars(tmp_path_factory) -> dict[str, list[Bar]]:
    root = fixtures.build(tmp_path_factory.mktemp("fx"))
    return store.load_bars(None, fixtures.START, fixtures.END, root=root)


def _scramble(bars: dict[str, list[Bar]], keep_from: date, keep_to: date
              ) -> dict[str, list[Bar]]:
    """Multiply every price outside [keep_from, keep_to] by a random factor."""
    rng = np.random.default_rng(0)
    out = {}
    for s, bs in bars.items():
        new = []
        for b in bs:
            if keep_from <= b.day <= keep_to:
                new.append(b)
            else:
                f = float(rng.uniform(0.2, 5.0))
                new.append(dataclasses.replace(b, open=b.open * f, high=b.high * f,
                                               low=b.low * f, close=b.close * f))
        out[s] = new
    return out


@pytest.mark.parametrize("bench", ["auto", "EW"])
@pytest.mark.parametrize("sym,day", [("AAA", date(2012, 6, 1)), ("CCC", date(2013, 9, 2)),
                                     ("DDD", date(2014, 6, 2)), ("EEE", date(2017, 11, 1))])
def test_labels_use_only_the_outcome_window(fixture_bars, bench, sym, day):
    cfg = LabelConfig(horizons={"1y": 1}, benchmark=bench)
    base = label_pairs([(sym, day)], fixture_bars, PSE_FEES, cfg).row(0, named=True)
    assert base["label_1y"] is not None and base["label_risk_1y"] is not None
    hz = add_years(base["entry_day"], 1)
    moved = label_pairs([(sym, day)], _scramble(fixture_bars, day, hz), PSE_FEES, cfg).row(
        0, named=True)
    for col in ("ret_1y", "bench_1y", "label_1y", "label_risk_1y"):
        assert moved[col] == base[col], col  # exact: no out-of-window input at all
    # sanity: the window itself does move the label
    inside = label_pairs([(sym, day)], _scramble(fixture_bars, day, day + timedelta(days=30)),
                         PSE_FEES, cfg).row(0, named=True)
    assert inside["label_1y"] != pytest.approx(base["label_1y"])


def test_delisted_name_force_liquidated_then_cash(fixture_bars):
    day = date(2014, 6, 2)
    lab = label_pairs([("DDD", day)], fixture_bars, FeeModel.zero(), ONE_Y).row(0, named=True)
    ddd = [b for b in fixture_bars["DDD"] if b.day > day]
    last = ddd[-1]
    assert last.day < fixtures.DELISTED["DDD"]
    assert lab["ret_1y"] == pytest.approx(last.close / ddd[0].open - 1)
    assert lab["label_1y"] == pytest.approx(lab["ret_1y"] - lab["bench_1y"])


def test_stop_without_delisting_exits_at_last_close_and_warns():
    days = weekdays(date(2010, 1, 4), date(2012, 6, 29))
    stop = date(2010, 9, 30)

    def closes(d):
        return 100.0 if d <= date(2010, 3, 1) else 130.0

    x = series("X", [d for d in days if d <= stop], closes)  # no delisted_on
    y = series("Y", days, lambda d: 50.0)
    psei = series("PSEI", days, lambda d: 1000.0 if d <= date(2010, 3, 1) else 1100.0)
    bars = {"X": x, "Y": y, "PSEI": psei}
    lab = label_pairs([("X", date(2010, 3, 1))], bars, FeeModel.zero(), ONE_Y).row(0, named=True)
    assert lab["ret_1y"] == pytest.approx(0.30)  # exit at the last close, cash after
    assert lab["label_1y"] == pytest.approx(0.30 - 0.10)
    w = stopped_trading_warnings(bars)
    assert w["symbol"].to_list() == ["X"]        # not Y (still trading), not PSEI
    assert w["last_day"].to_list() == [stop]
    assert w["kind"].to_list() == ["stopped_trading_no_delisting"]
    # a properly delisted name is not flagged
    bars["X"] = series("X", [d for d in days if d <= stop], closes, delisted_on=stop)
    assert stopped_trading_warnings(bars).height == 0


def test_equal_weight_benchmark_hand_computed():
    days = weekdays(date(2010, 1, 4), date(2010, 1, 8))
    a = series("A", days, lambda d: {4: 10, 5: 11, 6: 11, 7: 12.1, 8: 12.1}[d.day])
    b = series("B", days[:3], lambda d: {4: 20, 5: 18, 6: 18}[d.day], date(2010, 1, 7))
    name, _cal, ret = benchmark_returns({"A": a, "B": b}, LabelConfig(benchmark="EW"))
    assert name == "equal_weight"
    # day2: mean(+10%, -10%) = 0; day3: 0; day4: A +10% only (B delisted); day5: 0
    assert np.isnan(ret[0])
    assert ret[1:] == pytest.approx([0.0, 0.0, 0.1, 0.0])


def test_auto_benchmark_falls_back_to_equal_weight():
    bars = known_market()
    del bars["PSEI"]
    lab = label_pairs([("X", DECISION)], bars, FeeModel.zero(), ONE_Y)
    assert lab["benchmark"][0] == "equal_weight"
    assert lab["label_1y"][0] == pytest.approx(0.0)  # X is the whole universe


def test_zero_price_bar_is_dropped_not_infinite():
    """A real PSE EDGE row with open = close = 0 made the EW benchmark infinite, so every
    label window over that day was silently null."""
    days = weekdays(date(2010, 1, 4), date(2011, 12, 30))
    m = {"X": series("X", days, lambda d: 100.0), "Y": series("Y", days, lambda d: 50.0)}
    bad = date(2010, 6, 1)
    m["Y"] = [dataclasses.replace(b, open=0.0, close=0.0) if b.day == bad else b
              for b in m["Y"]]
    _, _, r = benchmark_returns(m, LabelConfig(benchmark="EW"))
    assert np.isfinite(r[1:]).all()
    lab = label_pairs([("X", DECISION), ("Y", DECISION)], m, FeeModel.zero(),
                      LabelConfig(horizons={"1y": 1}, benchmark="EW"))
    assert lab["label_1y"].to_list() == pytest.approx([0.0, 0.0])
    clean, warn = drop_invalid_bars(m)
    assert len(clean["Y"]) == len(m["Y"]) - 1 and clean["X"] == m["X"]
    assert warn["symbol"].to_list() == ["Y"] and warn["last_day"].to_list() == [bad]
