from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from ttm.archetypes import BuyHoldParams
from ttm.contracts import Bar
from ttm.data import fixtures
from ttm.engine import FeeModel
from ttm.runs import RunSpec, build_specs, default_specs, load_all, quarter_starts, run_grid
from ttm.runs.__main__ import main

COLUMNS = ["run_id", "archetype", "params_id", "start", "symbol", "day", "action", "weight",
           "label_1y", "label_10y", "label_risk_1y", "label_risk_10y", "benchmark"]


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


def test_quarter_starts():
    days = [date(2010, 1, 4), date(2010, 2, 1), date(2010, 4, 5), date(2010, 7, 1),
            date(2010, 10, 4)]
    assert quarter_starts(days, date(2010, 9, 30)) == days[:1] + days[2:4]


def test_seed_shifts_params_seed():
    a = build_specs([date(2010, 1, 4)], ("buyhold",), seed=0)
    b = build_specs([date(2010, 1, 4)], ("buyhold",), seed=1)
    assert [s.params.seed + 1000 for s in a] == [s.params.seed for s in b]
    with pytest.raises(ValueError):
        build_specs([date(2010, 1, 4)], ("news",))


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    root = fixtures.build(tmp_path_factory.mktemp("fx"))
    return root, load_all(root)


def test_fixture_runner_deterministic_and_parallel_equal(fx):
    root, bars = fx
    specs = default_specs(bars, seed=3)
    assert len(specs) >= 3000  # thousands of runs on the fixture
    sub = specs[::150]
    fees = FeeModel(0.0025, 20.0, 0.12, 0.00005, 0.0001, 0.001)
    serial = run_grid(bars, sub, fees, workers=1)
    par1 = run_grid(bars, sub, fees, workers=2, root=root)
    par2 = run_grid(bars, sub, fees, workers=2, root=root)
    assert serial.height > 0 and serial.columns == COLUMNS
    assert par1.equals(par2)
    assert serial.equals(par1)


def test_fixture_table_shape(fx):
    _, bars = fx
    specs = [s for s in default_specs(bars) if s.start.year in (2010, 2019)][::10]
    t = run_grid(bars, specs, FeeModel.zero(), workers=1)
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
    assert t["benchmark"].unique().to_list() == ["EW"]
    assert "6 runs" in capsys.readouterr().out

