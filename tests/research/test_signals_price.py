from datetime import date, timedelta

import numpy as np
import pytest

from ttm.data import fixtures
from ttm.research.contracts import Panel
from ttm.research.panel import build_panel
from ttm.research.signals import calendar as cal
from ttm.research.signals import price

ALL = price.grid() + cal.grid()


def _synthetic(t=700, n=12, seed=0) -> Panel:
    rng = np.random.default_rng(seed)
    days, d = [], date(2015, 1, 5)
    while len(days) < t:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    ret = rng.normal(0.0005, 0.02, (t, n))
    value = rng.lognormal(15, 1, (t, n))
    value[rng.random((t, n)) < 0.1] = np.nan
    listed = np.ones((t, n), dtype=bool)
    listed[:100, 0] = False                     # late listing
    listed[500:, 1] = False                     # delisting
    ret[~listed] = np.nan
    ret[100, 0] = np.nan
    close = 100 * np.cumprod(1 + np.nan_to_num(ret), axis=0)
    med = np.full((t, n), 1e6) * rng.uniform(0.5, 2, (t, n))
    return Panel(days=tuple(days), symbols=tuple(f"S{i}" for i in range(n)), open=close,
                 close=close, value=value, ret=ret, oret=ret, med_value=med,
                 spread=np.full((t, n), 0.02), board_lot=np.ones((t, n)), listed=listed,
                 bench_ret=rng.normal(0.0004, 0.01, t))


@pytest.fixture(scope="module")
def fixture_panel(tmp_path_factory):
    root = fixtures.build(tmp_path_factory.mktemp("store"))
    return build_panel(end=date(2020, 12, 31), root=root)


@pytest.fixture(scope="module")
def synth():
    return _synthetic()


def _panels(fixture_panel, synth):
    return [fixture_panel, synth]


def test_names_unique_and_families():
    names = [s.name for s in ALL]
    assert len(names) == len(set(names)) == 22
    assert all(s.family and isinstance(s.params(), dict) for s in ALL)


@pytest.mark.parametrize("sig", ALL, ids=lambda s: s.name)
def test_shape_nan_unlisted_and_truncation(sig, fixture_panel, synth):
    for p in _panels(fixture_panel, synth):
        s = sig.scores(p)
        assert s.shape == p.ret.shape
        assert np.isnan(s[~p.listed]).all()
        assert not np.isinf(s).any()
        assert np.isfinite(s).any(), "signal never produces a score"
        rng = np.random.default_rng(1)
        rows = [len(p.days) - 1] + [int(x) for x in rng.integers(0, len(p.days), 4)]
        for t in rows:
            np.testing.assert_allclose(sig.scores(p.upto(t))[t], s[t], rtol=1e-9, atol=1e-12,
                                       equal_nan=True)


def _tiny(ret_col, bench=None) -> Panel:
    t = len(ret_col)
    days = tuple(date(2020, 1, 6) + timedelta(days=i) for i in range(t))
    ret = np.array(ret_col, dtype=float)[:, None]
    z = np.ones((t, 1))
    return Panel(days=days, symbols=("A",), open=z, close=z, value=z * 1e6, ret=ret, oret=ret,
                 med_value=z * 1e6, spread=z * 0.02, board_lot=z,
                 listed=np.ones((t, 1), dtype=bool),
                 bench_ret=np.zeros(t) if bench is None else bench)


def test_momentum_hand_value():
    # rows 0..5; mom lookback 4 skip 1 at t=5: rets at rows 2,3,4 compounded.
    p = _tiny([np.nan, 0.1, 0.2, -0.5, 0.3, 0.9])
    s = price.Momentum(4, 1).scores(p)[:, 0]
    assert s[5] == pytest.approx(1.2 * 0.5 * 1.3 - 1)
    assert np.isnan(s[:4]).all()           # not enough history (row 1 is the first finite ret)
    assert s[4] == pytest.approx(1.1 * 1.2 * 0.5 - 1)


def test_reversal_hand_value():
    p = _tiny([np.nan, 0.1, 0.2, -0.5, 0.3, 0.9])
    s = price.Reversal(2).scores(p)[:, 0]
    assert s[5] == pytest.approx(-(1.3 * 1.9 - 1))
    assert s[3] == pytest.approx(-(1.2 * 0.5 - 1))
    assert np.isnan(s[:2]).all()


def test_calendar_rules():
    days = (date(2020, 1, 30), date(2020, 1, 31), date(2020, 2, 3), date(2020, 2, 4),
            date(2020, 2, 5), date(2020, 4, 29), date(2020, 4, 30), date(2020, 5, 1))
    t = len(days)
    z = np.ones((t, 1))
    p = Panel(days=days, symbols=("A",), open=z, close=z, value=z, ret=z * 0.0, oret=z,
              med_value=z, spread=z, board_lot=z, listed=np.ones((t, 1), dtype=bool),
              bench_ret=np.zeros(t))
    tom = cal.TurnOfMonth().scores(p)[:, 0]
    # next weekday: Jan31 (last wd) yes, Feb3 (1st) yes, Feb4 (2nd) yes, Feb5 (3rd) yes,
    # Feb6 (4th) no, Apr30 (last wd) yes, May1 (1st) yes, May4 (2nd) yes
    assert list(np.isfinite(tom)) == [True, True, True, True, False, True, True, True]
    sim = cal.SellInMay().scores(p)[:, 0]
    assert list(np.isfinite(sim)) == [True] * 6 + [False, False]
