from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from ttm.data import fixtures, load_bars, load_macro, store, universe


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixtures.build(tmp_path_factory.mktemp("store"))


# (1) no bar or macro point with as_of > query as_of is ever returned

def test_no_bar_from_the_future(root):
    rng = np.random.default_rng(0)
    days = fixtures.trading_days()
    for _ in range(40):
        q = days[int(rng.integers(0, len(days)))]
        bars = load_bars(None, fixtures.START, fixtures.END, as_of=q, root=root)
        assert bars, "fixture store should not be empty"
        for rows in bars.values():
            assert all(b.as_of <= q for b in rows)
            assert all(b.day <= q for b in rows)


def test_default_as_of_is_window_end(root):
    end = date(2014, 5, 9)  # correction (as_of 2014-05-12) is not yet public
    bars = load_bars(["AAA"], fixtures.START, end, root=root)["AAA"]
    assert max(b.as_of for b in bars) <= end


def test_correction_visible_only_after_its_as_of(root):
    d = fixtures.CORRECTED_DAY
    before = load_bars(["AAA"], d, d, as_of=fixtures.CORRECTION_AS_OF - timedelta(days=1),
                       root=root)["AAA"]
    after = load_bars(["AAA"], d, d, as_of=fixtures.CORRECTION_AS_OF, root=root)["AAA"]
    assert len(before) == len(after) == 1
    assert before[0].as_of == d and after[0].as_of == fixtures.CORRECTION_AS_OF
    assert before[0].close == pytest.approx(after[0].close * 10)


def test_delisting_date_not_leaked(root):
    """Bar.delisted_on is future knowledge until the delisting happens."""
    gone = fixtures.DELISTED["DDD"]
    early = load_bars(["DDD"], fixtures.START, date(2012, 1, 2), root=root)["DDD"]
    assert early and all(b.delisted_on is None for b in early)
    late = load_bars(["DDD"], fixtures.START, gone, root=root)["DDD"]
    assert late and all(b.delisted_on == gone for b in late)


def test_macro_point_in_time(root):
    q = date(2013, 3, 5)
    pts = load_macro(None, as_of=q, root=root)
    assert set(pts) == {"PH_CPI", "BSP_RATE", "PHP_USD", "OIL_BRENT", "SP500", "VIX"}
    for series in pts.values():
        assert all(p.as_of <= q for p in series)
    # Feb 2013 CPI is public on Mar 10, so on Mar 5 the latest month is Jan 2013
    assert pts["PH_CPI"][-1].period == date(2013, 1, 1)
    # US close of day d is known in Manila on d + 1
    assert pts["SP500"][-1].period < q


def test_macro_revision_vintages(root):
    p = fixtures.CPI_REVISED_PERIOD
    first = load_macro(["PH_CPI"], as_of=date(2016, 7, 15), root=root)["PH_CPI"][-1]
    later = load_macro(["PH_CPI"], as_of=date(2016, 9, 1), start=p, root=root)["PH_CPI"][0]
    assert first.period == later.period == p
    assert later.value == pytest.approx(first.value * 1.01)


def test_save_rejects_impossible_as_of(tmp_path):
    bad = pl.DataFrame([("X", date(2020, 1, 2), 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                         date(2020, 1, 1), "t")], schema=list(store.BAR_SCHEMA), orient="row")
    with pytest.raises(ValueError):
        store.save_bars(bad, tmp_path)


# (2) delisted names are in the universe before delisting and gone after

def test_universe_delisted_before_and_after(root):
    for sym, gone in fixtures.DELISTED.items():
        assert sym in universe(gone - timedelta(days=1), root=root)
        assert sym not in universe(gone, root=root)
        assert sym not in universe(gone + timedelta(days=365), root=root)
    assert "CCC" not in universe(date(2012, 5, 31), root=root)
    assert "CCC" in universe(date(2012, 6, 1), root=root)


def test_delisted_bars_stop_at_delisting(root):
    for sym, gone in fixtures.DELISTED.items():
        rows = load_bars([sym], fixtures.START, fixtures.END, root=root)[sym]
        assert rows and rows[-1].day < gone
        assert rows[-1].day >= gone - timedelta(days=7)


# (3) survivorship: a survivors-only universe overstates returns; the store does not

def _eq_weight_return(root, symbols, start, end):
    bars = load_bars(symbols, start, end, root=root)
    rets = [b[-1].close / b[0].close - 1 for b in bars.values() if b]
    return sum(rets) / len(rets)


def test_survivorship_bias_visible(root):
    start, end = date(2011, 1, 3), date(2020, 12, 31)
    pit = [s for s in universe(start, root=root) if s != "PSEI"]
    survivors = [s for s in universe(end, root=root) if s != "PSEI" and s in pit]
    assert set(fixtures.DELISTED) <= set(pit)
    assert not set(fixtures.DELISTED) & set(survivors)
    full = _eq_weight_return(root, pit, start, end)  # holds delisted names to delisting
    biased = _eq_weight_return(root, survivors, start, end)
    assert biased > full
