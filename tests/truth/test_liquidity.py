import numpy as np
import pytest

from ttm.engine.fees import load_fees
from ttm.truth.costs import cost_frac, round_trip
from ttm.truth.liquidity import SPREAD_CAP, board_lot, spread_estimate, tick


def _series(n=300, s=0.01, seed=0, price=50.0):
    """Efficient price random walk; close is bid or ask at random; wide intraday range."""
    rng = np.random.default_rng(seed)
    m = price * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    c = m * (1 + rng.choice([-1, 1], n) * s / 2)
    h = np.maximum(m * 1.01, c)
    lo = np.minimum(m * 0.99, c)
    return h[:, None], lo[:, None], c[:, None]


def test_band_edges():
    px = np.array([0.0099, 0.01, 4.99, 5.0, 4999.0, 5000.0, np.nan])
    t = tick(px)
    assert t[2] == 0.01 and t[3] == 0.01 and t[5] == 5.0 and np.isnan(t[6])
    lot = board_lot(px)
    assert lot[0] == 1_000_000 and lot[1] == 100_000
    assert lot[2] == 1000 and lot[3] == 100 and lot[5] == 5


def test_truncation_invariance():
    h, lo, c = _series()
    full = spread_estimate(h, lo, c)
    for k in (50, 120, 299):
        part = spread_estimate(h[: k + 1], lo[: k + 1], c[: k + 1])
        np.testing.assert_array_equal(part[k], full[k])


def test_floor_and_cap():
    h, lo, c = _series(60)
    est = spread_estimate(h, lo, c)
    assert np.all(est >= tick(c) / c - 1e-15) and np.all(est <= SPREAD_CAP)
    flat = np.full((40, 1), 100.0)  # no information: floor
    np.testing.assert_allclose(spread_estimate(flat, flat, flat), tick(flat) / flat)
    wide = spread_estimate(flat * 1.5, flat * 0.5, flat)
    assert np.all(wide <= SPREAD_CAP)


def test_nan_columns_stay_nan():
    h, lo, c = _series(40)
    c2 = np.full_like(c, np.nan)
    assert np.all(np.isnan(spread_estimate(h, lo, c2)))


def test_recovers_known_spread():
    h, lo, c = _series(2000, s=0.01)
    est = spread_estimate(h, lo, c)
    assert 0.005 < np.nanmedian(est[100:]) < 0.02


def test_sell_minus_buy_is_sales_tax():
    f = load_fees()
    sp = np.array([[0.0, 0.01], [0.02, 0.05]])
    np.testing.assert_allclose(cost_frac("sell", sp) - cost_frac("buy", sp), f.sales_tax_rate)
    np.testing.assert_allclose(round_trip(sp), cost_frac("buy", sp) + cost_frac("sell", sp))
    assert cost_frac("buy", sp).shape == sp.shape
    with pytest.raises(ValueError):
        cost_frac("hold", sp)
