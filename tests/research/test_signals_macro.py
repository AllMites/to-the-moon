from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ttm.data import fixtures
from ttm.research.contracts import Panel
from ttm.research.panel import build_panel
from ttm.research.signals import macro, news


def _synthetic(t: int = 700, n: int = 9, start: date = date(2015, 1, 5), seed: int = 0) -> Panel:
    rng = np.random.default_rng(seed)
    days, d = [], start
    while len(days) < t:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    shape = (t, n)
    ret = rng.normal(0.0003, 0.015, shape)
    listed = np.ones(shape, dtype=bool)
    listed[:, 0] = False
    listed[:100, 1] = False       # lists late
    ret[:100, 1] = np.nan
    rate = np.full(t, 4.0)
    rate[150:] = 4.25
    rate[400:] = 4.5
    mac = {
        "BSP_RATE": rate,
        "OIL_BRENT": 60 * np.exp(np.cumsum(rng.normal(0, 0.02, t))),
        "PHP_USD": 50 * np.exp(np.cumsum(rng.normal(0, 0.004, t))),
        "SP500": 2000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, t))),
        "VIX": 15 * np.exp(np.cumsum(rng.normal(0, 0.05, t))),
        "PH_CPI": np.linspace(100, 110, t),
    }
    z = np.zeros(shape)
    return Panel(days=tuple(days), symbols=tuple(f"S{i}" for i in range(n)), open=z + 1,
                 close=z + 1, value=z + 1e7, ret=ret, oret=ret.copy(), med_value=z + 1e7,
                 spread=z + 0.02, board_lot=z + 1, listed=listed,
                 bench_ret=rng.normal(0, 0.01, t), macro=mac)


def _news_store(root, panel: Panel, seed: int = 1, extra=()):
    """Three slots a day (00:00, 12:00, 18:00 UTC) of random tone, plus `extra` items."""
    rng = np.random.default_rng(seed)
    rows, d = [], panel.days[0] - timedelta(days=70)
    while d <= panel.days[-1] + timedelta(days=2):
        for h in (0, 12, 18):
            rows.append((datetime(d.year, d.month, d.day, h, tzinfo=UTC), "s",
                         float(rng.normal(-1, 2)), None, ""))
        d += timedelta(days=1)
    rows += list(extra)
    df = pl.DataFrame(rows, schema={"published_at": pl.Datetime("us", "UTC"), "source": pl.String,
                                    "tone": pl.Float64, "goldstein": pl.Float64,
                                    "themes": pl.String}, orient="row")
    root.mkdir(parents=True, exist_ok=True)
    df.write_parquet(root / "news.parquet")


def _same(a, b):
    np.testing.assert_array_equal(a, b)  # NaN-equal, exact


@pytest.fixture(scope="module")
def fixture_panel(tmp_path_factory):
    return build_panel(end=date(2020, 12, 31), root=fixtures.build(tmp_path_factory.mktemp("s")))


@pytest.fixture(scope="module")
def news_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("news")
    _news_store(root, _synthetic())
    return root


def _variants(root):
    return macro.grid() + [replace(v, root=str(root)) for v in news.grid()]


def test_grid_sizes_and_names_unique(news_root):
    g = _variants(news_root)
    assert len(macro.grid()) == 6 and len(news.grid()) == 2
    assert len({v.name for v in g}) == len(g)
    assert all(isinstance(v.family, str) and isinstance(v.params(), dict) for v in g)


@pytest.mark.parametrize("which", range(8))
def test_variant_synthetic_contract(which, news_root):
    panel = _synthetic()
    v = _variants(news_root)[which]
    s = v.scores(panel)
    assert s.shape == panel.ret.shape
    assert np.isnan(s[~panel.listed]).all()
    assert np.isfinite(s).any(), v.name
    for t in (80, 300, 450, 600, 699):
        _same(v.scores(panel.upto(t))[t], s[t])


@pytest.mark.parametrize("which", range(6))
def test_macro_fixture_panel(which, fixture_panel):
    v = macro.grid()[which]
    s = v.scores(fixture_panel)
    assert s.shape == fixture_panel.ret.shape
    assert np.isnan(s[~fixture_panel.listed]).all()
    for t in np.random.default_rng(3).choice(len(fixture_panel.days), 5, replace=False):
        _same(v.scores(fixture_panel.upto(int(t)))[int(t)], s[int(t)])


def test_news_without_store_is_all_nan(tmp_path, fixture_panel, caplog):
    v = news.NewsTilt(window=7, root=str(tmp_path / "none"))
    with caplog.at_level("WARNING"):
        s = v.scores(fixture_panel)
        v.scores(fixture_panel)
    assert s.shape == fixture_panel.ret.shape and np.isnan(s).all()
    assert sum("no news store" in r.message for r in caplog.records) == 1


def test_beta_two_scores_twice_beta_one():
    p = _synthetic(t=400, n=3)
    rng = np.random.default_rng(5)
    df = rng.normal(0.002, 0.01, 400)          # rising factor: trend sign is +1
    p.macro["PHP_USD"] = 50 * np.exp(np.cumsum(df))
    ret = np.full((400, 3), np.nan)
    ret[1:, 0] = 2 * np.diff(np.log(p.macro["PHP_USD"]))
    ret[1:, 1] = 1 * np.diff(np.log(p.macro["PHP_USD"]))
    ret[1:, 2] = -1 * np.diff(np.log(p.macro["PHP_USD"]))
    p = replace(p, ret=ret, listed=np.ones((400, 3), dtype=bool))
    s = macro.MacroTilt("PHP_USD").scores(p)[-1]
    assert s[1] == pytest.approx(1.0) and s[0] == pytest.approx(2.0) and s[2] == pytest.approx(-1.0)


def test_rate_nan_when_rate_did_not_move():
    p = _synthetic(t=700)
    s = macro.RateSensitivity().scores(p)
    assert np.isnan(s[:150]).all()                # no move yet
    assert np.isfinite(s[300:, 2:]).any()
    flat = replace(p, macro={**p.macro, "BSP_RATE": np.full(700, 4.0)})
    assert np.isnan(macro.RateSensitivity().scores(flat)).all()


def test_us_lead_uses_previous_return():
    p = _synthetic(t=400, n=2)
    sp = p.macro["SP500"]
    chg = np.full(400, np.nan)
    chg[1:] = np.log(sp[1:] / sp[:-1])
    ret = np.full((400, 2), np.nan)
    ret[2:, 0] = 3 * chg[1:-1]                    # reacts to yesterday's S&P return
    ret[2:, 1] = 0.0
    ret[2:, 1] += np.random.default_rng(1).normal(0, 1e-3, 398)
    p = replace(p, ret=ret, listed=np.ones((400, 2), dtype=bool))
    s = macro.UsLead().scores(p)
    assert s[-1, 0] == pytest.approx(3 * chg[-1], rel=1e-6)
    assert abs(s[-1, 1]) < abs(s[-1, 0])


def test_news_after_cutoff_does_not_change_score(tmp_path):
    p = _synthetic()
    t = 450
    d = p.days[t]
    base, late, early = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    _news_store(base, p)
    big = (datetime(d.year, d.month, d.day, 8, 0, 1, tzinfo=UTC), "x", 9.0, None, "")
    _news_store(late, p, extra=[big])
    ok = (datetime(d.year, d.month, d.day, 7, 59, 59, tzinfo=UTC), "x", 9.0, None, "")
    _news_store(early, p, extra=[ok])
    for w in (7, 30):
        a = news.NewsTilt(window=w, root=str(base)).scores(p)
        b = news.NewsTilt(window=w, root=str(late)).scores(p)
        c = news.NewsTilt(window=w, root=str(early)).scores(p)
        _same(a[t], b[t])
        assert np.isfinite(a[t]).any()
        assert not np.array_equal(a[t + 1], b[t + 1], equal_nan=True)
        assert not np.array_equal(a[t], c[t], equal_nan=True)   # before cutoff it does count


def test_news_nan_before_coverage(news_root):
    p = _synthetic()
    s = news.NewsTilt(window=30, root=str(news_root)).scores(p)
    first_ok = date(2015, 2, 19) + timedelta(days=60)
    k = next(i for i, d in enumerate(p.days) if d >= first_ok)
    assert np.isnan(s[:k]).all()
