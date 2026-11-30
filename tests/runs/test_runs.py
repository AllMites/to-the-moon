from __future__ import annotations

import json

from datetime import date, datetime, timedelta

import polars as pl
import pytest

from ttm.archetypes import BuyHoldParams, NewsParams
from ttm.contracts import Bar
from ttm.data import fixtures
from ttm.engine import FeeModel
from ttm.features import NewsToneSignal
from ttm.runs import (
    RunSpec,
    build_specs,
    default_specs,
    executed_share,
    load_all,
    quarter_starts,
    run_grid,
)
from ttm.runs.__main__ import main

COLUMNS = ["run_id", "archetype", "params_id", "start", "symbol", "day", "action", "weight",
           "notional", "executed", "label_1y", "label_10y", "label_risk_1y", "label_risk_10y", "benchmark"]


def _news(tone_of=lambda ts: 0.0, start=datetime(2012, 1, 1), end=datetime(2021, 1, 1)):
    """Synthetic market-wide news every 6 hours, tone given by `tone_of(published_at)`."""
    ts, t = [], start
    while t < end:
        ts.append(t)
        t += timedelta(hours=6)
    return pl.DataFrame({"published_at": ts, "source": "x",
                         "tone": [float(tone_of(x)) for x in ts], "goldstein": None,
                         "themes": ""}, schema_overrides={"goldstein": pl.Float64})


def _series(sym: str, days: list[date], close_of) -> list[Bar]:
    bars, prev = [], None
    for d in days:
        c = float(close_of(d))
        o = c if prev is None else prev
        bars.append(Bar(sym, d, o, max(o, c), min(o, c), c, 1000.0, d))
        prev = c
    return bars


def test_buy_and_hold_run_gives_hand_computed_excess():
    days = [date(2010, 1, 4) + timedelta(days=i) for i in range(3 * 366)]
    days = [d for d in days if d.weekday() < 5]
    start = date(2010, 3, 1)
    x = _series("X", days, lambda d: 100.0 if d <= start else (
        150.0 if d >= date(2011, 2, 1) else 120.0))
    psei = _series("PSEI", days, lambda d: 1000.0 if d <= start else 1100.0)
    spec = RunSpec(0, "buyhold", BuyHoldParams(), "n_names=0;seed=0", start)
    out = run_grid({"X": x, "PSEI": psei}, [spec], FeeModel.zero(), workers=1)
    assert out.columns == COLUMNS
    assert out.height == 1  # one buy, then hold forever; PSEI is never traded
    row = out.row(0, named=True)
    assert (row["symbol"], row["day"], row["action"], row["weight"]) == ("X", start, "buy", 1.0)
    assert row["benchmark"] == "PSEI"
    assert row["label_1y"] == pytest.approx(0.5 - 0.1)  # X 100 -> 150, PSEI 1000 -> 1100
    assert row["label_10y"] is None                     # data ends 2012
    assert row["notional"] == pytest.approx(1_000_000.0)  # all cash into X: weight 0 -> 1
    # fees are charged on that notional, not on a fixed 100,000 PHP
    fees = FeeModel(0.0025, 20.0, 0.12, 0.00005, 0.0001, 0.001)
    paid = run_grid({"X": x, "PSEI": psei}, [spec], fees, workers=1).row(0, named=True)
    n = 1_000_000.0
    net = (1.5 * n - fees.total(1.5 * n, "sell")) / (n + fees.total(n, "buy")) - 1
    assert paid["label_1y"] == pytest.approx(net - 0.1)


def _news_market():
    days = [d for d in (date(2015, 1, 5) + timedelta(days=i) for i in range(3 * 365))
            if d.weekday() < 5]
    return {"X": _series("X", days, lambda d: 100.0 + d.toordinal() % 7),
            "Y": _series("Y", days, lambda d: 50.0 + d.toordinal() % 5),
            "PSEI": _series("PSEI", days, lambda d: 1000.0)}


def test_news_reactor_runs_on_news_tone_7_without_future_news():
    bars = _news_market()
    switch = datetime(2015, 9, 1)
    # tone +5 (good news) from 2012 until the switch, -5 after: buy, then exit
    news = _news(lambda t: -5.0 if t >= switch else 5.0)
    spec = RunSpec(0, "news", NewsParams(0.3, -0.3, 0.25), "b", date(2015, 1, 5))
    out = run_grid(bars, [spec], FeeModel.zero(), workers=1, news=news)
    assert out.height > 0 and set(out["archetype"]) == {"news"}
    # coverage starts 2015-02-19: the signal is null (no action) until a full 7-day window
    # fits, although the frame has good news since 2012
    assert out["day"].min() == date(2015, 2, 26)
    assert set(out.filter(pl.col("day") < date(2015, 9, 1))["action"]) == {"buy"}
    sells = out.filter(pl.col("action") == "sell")
    sig = NewsToneSignal(news)
    first_sell = min(d for d in sells["day"])
    tdays = [b.day for b in bars["X"]]
    assert first_sell > switch.date() and sig("X", first_sell) <= -0.3
    assert all(sig("X", d) > -0.3 for d in tdays if date(2015, 2, 26) <= d < first_sell)
    # news published after a decision day's cutoff cannot change that day's decisions
    cut = datetime(2016, 3, 1, 8, 0)
    late = news.with_columns(pl.when(pl.col("published_at") > cut).then(pl.col("tone") + 500)
                             .otherwise(pl.col("tone")).alias("tone"))
    alt = run_grid(bars, [spec], FeeModel.zero(), workers=1, news=late)
    early = pl.col("day") <= date(2016, 3, 1)
    assert out.filter(early).drop("label_1y", "label_risk_1y", "label_10y",
                                  "label_risk_10y").equals(
        alt.filter(early).drop("label_1y", "label_risk_1y", "label_10y", "label_risk_10y"))
    assert not out.equals(alt)


def test_news_signal_null_before_coverage_and_scaled():
    sig = NewsToneSignal(_news(lambda t: 30.0))
    assert sig("X", date(2014, 6, 2)) is None       # before GDELT 2 coverage
    assert sig("X", date(2016, 6, 1)) == 1.0         # 30 / 10 clipped to 1
    assert NewsToneSignal(None)("X", date(2016, 6, 1)) is None
    half = NewsToneSignal(_news(lambda t: -4.0))
    assert half("Y", date(2016, 6, 1)) == pytest.approx(-0.4)


def test_news_specs_without_news_frame_fail_loudly():
    bars = _news_market()
    spec = RunSpec(0, "news", NewsParams(), "b", date(2015, 1, 5))
    with pytest.raises(ValueError, match="news"):
        run_grid(bars, [spec], FeeModel.zero(), workers=1)


def test_quarter_starts():
    days = [date(2010, 1, 4), date(2010, 2, 1), date(2010, 4, 5), date(2010, 7, 1),
            date(2010, 10, 4)]
    assert quarter_starts(days, date(2010, 9, 30)) == days[:1] + days[2:4]


def test_seed_shifts_params_seed():
    a = build_specs([date(2010, 1, 4)], ("buyhold",), seed=0)
    b = build_specs([date(2010, 1, 4)], ("buyhold",), seed=1)
    assert [s.params.seed + 1000 for s in a] == [s.params.seed for s in b]
    assert {s.archetype for s in build_specs([date(2010, 1, 4)])} == {
        "momentum", "disposition", "dca", "buyhold", "news"}


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    root = fixtures.build(tmp_path_factory.mktemp("fx"))
    return root, load_all(root)


def test_fixture_runner_deterministic_and_parallel_equal(fx):
    root, bars = fx
    specs = default_specs(bars, seed=3)
    assert len(specs) >= 3000  # thousands of runs on the fixture
    sub = specs[::150]
    assert "news" in {s.archetype for s in sub}
    fees = FeeModel(0.0025, 20.0, 0.12, 0.00005, 0.0001, 0.001)
    news = _news(lambda t: 4.0 * ((t.toordinal() // 30) % 3 - 1))  # monthly regime flips
    serial = run_grid(bars, sub, fees, workers=1, news=news)
    par1 = run_grid(bars, sub, fees, workers=2, root=root, news=news)
    par2 = run_grid(bars, sub, fees, workers=2, root=root, news=news)
    assert serial.height > 0 and serial.columns == COLUMNS
    assert (serial["archetype"] == "news").any()
    assert par1.equals(par2)
    assert serial.equals(par1)


def test_fixture_table_shape(fx):
    _, bars = fx
    specs = [s for s in default_specs(bars) if s.start.year in (2010, 2019)][::10]
    t = run_grid(bars, specs, FeeModel.zero(), workers=1, news=_news())
    assert "PSEI" not in t["symbol"].to_list()
    assert set(t["action"].unique()) <= {"buy", "sell"}
    assert t["benchmark"].unique().to_list() == ["PSEI"]
    # 10y labels only for 2010 entries (fixture ends 2020-12-31); none for 2019 starts
    late = t.filter(pl.col("day") >= date(2011, 1, 1))
    assert late["label_10y"].null_count() == late.height
    assert t.filter(pl.col("day") < date(2010, 12, 1))["label_10y"].null_count() == 0
    # the last year of decisions has no 1y label
    assert t.filter(pl.col("day") > date(2020, 1, 2))["label_1y"].null_count() == \
        t.filter(pl.col("day") > date(2020, 1, 2)).height
    # delisted names are traded and labeled
    assert t.filter(pl.col("symbol") == "DDD")["label_1y"].is_not_null().any()


def test_cli_fixture(tmp_path, capsys):
    out = tmp_path / "runs.parquet"
    assert main(["--fixture", "--out", str(out), "--limit", "6", "--workers", "1",
                 "--benchmark", "EW"]) == 0
    t = pl.read_parquet(out)
    assert t.columns == COLUMNS and t.height > 0
    w = pl.read_parquet(tmp_path / "runs.warnings.parquet")  # beside the table
    assert w.columns == ["symbol", "last_day", "data_end", "kind", "detail"]
    assert t["benchmark"].unique().to_list() == ["equal_weight"]
    assert "6 runs" in capsys.readouterr().out
    s = json.loads((tmp_path / "runs.summary.json").read_text())  # beside the table
    assert s["n_decisions"] == t.height and s["n_runs"] == t["run_id"].n_unique()
    assert s["n_executed"] == int(t["executed"].sum())
    assert s["executed_share"] == pytest.approx(executed_share(t))
    for a, share in s["executed_share_by_archetype"].items():
        assert share == pytest.approx(executed_share(t.filter(pl.col("archetype") == a)))
    assert set(s["executed_share_by_archetype"]) == set(t["archetype"])
    for h in ("1y", "10y"):
        nl = s["null_label_share"][h]
        assert nl["all"] == pytest.approx(t[f"label_{h}"].is_null().mean())
        assert 0 <= nl["executed"] <= 1
    assert set(s["by_archetype"]) == set(t["archetype"])



def test_no_psei_falls_back_to_equal_weight_benchmark():
    days = [d for d in (date(2010, 1, 4) + timedelta(days=i) for i in range(3 * 366))
            if d.weekday() < 5]
    start = date(2010, 3, 1)
    x = _series("X", days, lambda d: 100.0 if d <= start else 150.0)
    y = _series("Y", days, lambda d: 100.0 if d <= start else 110.0)
    spec = RunSpec(0, "buyhold", BuyHoldParams(), "n_names=0;seed=0", start)
    out = run_grid({"X": x, "Y": y}, [spec], FeeModel.zero(), workers=1)  # no PSEI series
    assert out["benchmark"].unique().to_list() == ["equal_weight"]
    row = out.row(0, named=True)
    # buyhold picks one name; the benchmark is the mean of X (+50%) and Y (+10%) daily returns
    assert row["label_1y"] is not None


def test_skipped_orders_are_flagged_and_unlabeled():
    days = [d for d in (date(2010, 1, 4) + timedelta(days=i) for i in range(3 * 366))
            if d.weekday() < 5]
    start = date(2010, 3, 1)
    x = _series("X", days, lambda d: 100.0 if d <= start else 150.0)
    psei = _series("PSEI", days, lambda d: 1000.0 if d <= start else 1100.0)
    spec = RunSpec(0, "buyhold", BuyHoldParams(), "n_names=0;seed=0", start)
    fees = FeeModel(0.0025, 20.0, 0.12, 0.00005, 0.0001, 0.001, min_order_value=50_000.0)
    ok = run_grid({"X": x, "PSEI": psei}, [spec], fees, workers=1)
    assert ok["executed"].to_list() == [True] and executed_share(ok) == 1.0
    small = run_grid({"X": x, "PSEI": psei}, [spec], fees, cash=10_000.0, workers=1)
    assert small.height > 0                        # kept in the table for audit
    assert not small["executed"].any()             # engine skipped them: below min order value
    assert small["label_1y"].null_count() == small.height
    assert small["label_risk_1y"].null_count() == small.height
    assert executed_share(small) == 0.0
    assert executed_share(pl.concat([ok, small])) == pytest.approx(1 / (1 + small.height))


def test_thin_params_keeps_k_per_archetype_and_ends():
    from ttm.runs.__main__ import thin_params
    from ttm.runs.runner import build_specs
    sp = build_specs([date(2010, 1, 4), date(2011, 1, 3)], ("momentum", "buyhold"))
    t = thin_params(sp, 3)
    for arch in ("momentum", "buyhold"):
        pids = [s.params_id for s in sp if s.archetype == arch]
        kept = {s.params_id for s in t if s.archetype == arch}
        assert len(kept) == 3 and pids[0] in kept and pids[-1] in kept
    assert len(t) == 2 * 3 * 2 and len({s.run_id for s in t}) == len(t)
