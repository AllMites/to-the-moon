"""Benchmark series: proxy is point-in-time and capped, chain is continuous. No network."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ttm.data import fixtures, store
from ttm.research.contracts import BENCHMARK, TRUTH_DIR
from ttm.truth import benchmark as B


def _weekdays(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _hand_bars(n: int = 8) -> pl.DataFrame:
    """n names, Jan-Mar 2020. N0 trades 100x the value of the others and gains 10% on Feb 3."""
    rows = []
    for k in range(n):
        for d in _weekdays(date(2020, 1, 1), date(2020, 3, 31)):
            close = 110.0 if (k == 0 and d >= date(2020, 2, 3)) else 100.0
            rows.append((f"N{k}", f"N{k}", d, close, 1000.0 if k == 0 else 10.0))
    return pl.DataFrame(rows, schema=["symbol", "seg_symbol", "day", "close", "value"],
                        orient="row")


def _fixture_ok(tmp_path: Path) -> pl.DataFrame:
    root = fixtures.build(tmp_path)
    ok, _ = store.classify(store._latest(root, date(2030, 1, 1), None))
    return ok


# ---- weights ----------------------------------------------------------------

def test_capped_weights_respects_cap_and_sums_to_one():
    w = B.capped_weights(np.array([1000.0, 500, 10, 10, 10, 10, 10, 10, 10, 10]), 0.15)
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.15 + 1e-12
    assert w[0] == pytest.approx(0.15) and w[1] == pytest.approx(0.15)
    assert np.allclose(w[2:], w[2])      # uncapped names keep equal relative weight


def test_capped_weights_proportional_when_no_cap_binds():
    v = np.array([1.0, 2, 3, 4, 5, 6, 7, 8])
    assert np.allclose(B.capped_weights(v, 0.5), v / v.sum())


def test_capped_weights_too_few_names_falls_back_to_equal():
    assert np.allclose(B.capped_weights(np.array([9.0, 1.0, 1.0]), 0.15), 1 / 3)


# ---- proxy ------------------------------------------------------------------

def test_proxy_cap_binds_in_the_return():
    p = B.proxy_returns(_hand_bars(8), top_n=8, window=5, cap=0.15)
    r = dict(zip(p["day"].to_list(), p["ret"].to_list(), strict=True))
    # N0 would be ~93% of the value weight; capped to 15%, its +10% adds 1.5%
    assert r[date(2020, 2, 3)] == pytest.approx(0.015)
    assert r[date(2020, 2, 4)] == pytest.approx(0.0, abs=1e-12)
    assert min(r) == date(2020, 2, 3)    # first month end with a full window is Jan 31


def test_proxy_takes_only_top_n_by_median_value():
    bars = _hand_bars(8).with_columns(
        pl.when(pl.col("symbol") == "N0").then(pl.lit(0.0)).otherwise(pl.col("value"))
        .alias("value"))
    top = B.proxy_returns(bars, top_n=3, window=5, cap=0.5)   # N0 excluded: value 0
    assert top["ret"].abs().max() == pytest.approx(0.0, abs=1e-12)


def test_proxy_excludes_the_benchmark_itself():
    bars = _hand_bars(8)
    extra = bars.filter(pl.col("symbol") == "N1").with_columns(
        pl.lit("AETF").alias("symbol"), pl.lit("AETF").alias("seg_symbol"),
        pl.lit(1e9).alias("value"),
        pl.when(pl.col("day") >= date(2020, 2, 3)).then(pl.lit(150.0))
        .otherwise(pl.lit(100.0)).alias("close"))
    a = B.proxy_returns(bars, top_n=8, window=5)
    b = B.proxy_returns(pl.concat([bars, extra]), top_n=8, window=5)
    assert a.equals(b)


def test_proxy_uses_only_past_data(tmp_path):
    ok = _fixture_ok(tmp_path)
    full = B.proxy_returns(ok, top_n=3, window=40)
    cut = date(2016, 6, 15)
    part_ok, _ = store.classify(ok.filter(pl.col("day") <= cut).select(
        "symbol", "day", "open", "high", "low", "close", "volume", "value", "as_of", "source"))
    part = B.proxy_returns(part_ok, top_n=3, window=40)
    limit = cut - timedelta(days=10)     # the last bars of a truncated input may differ
    a = full.filter(pl.col("day") <= limit)
    b = part.filter(pl.col("day") <= limit)
    assert a.height > 1000 and a.equals(b)


def test_proxy_ignores_later_prices_and_values(tmp_path):
    ok = _fixture_ok(tmp_path)
    cut = date(2016, 6, 15)
    scrambled = ok.with_columns(
        pl.when(pl.col("day") > cut).then(pl.col("close") * 1.01).otherwise(pl.col("close"))
        .alias("close"),
        pl.when(pl.col("day") > cut).then(pl.col("value").reverse()).otherwise(pl.col("value"))
        .alias("value"))
    a = B.proxy_returns(ok, top_n=3, window=40).filter(pl.col("day") <= cut)
    b = B.proxy_returns(scrambled, top_n=3, window=40).filter(pl.col("day") <= cut)
    assert a.equals(b)


# ---- chain ------------------------------------------------------------------

def _proxy(days: list[date], r: float = 0.01) -> pl.DataFrame:
    return pl.DataFrame({"day": days, "ret": [r] * len(days)})


def test_chain_is_continuous_and_switches_at_fmetf_start():
    days = _weekdays(date(2020, 1, 1), date(2020, 1, 31))
    f_days = days[10:]
    f = pl.DataFrame({"day": f_days, "close": [100.0 * 1.02 ** i for i in range(len(f_days))]})
    c = B.chain(_proxy(days), f)
    assert c["day"].to_list() == days
    src = dict(zip(c["day"].to_list(), c["source"].to_list(), strict=True))
    assert src[days[10]] == "proxy"          # first FMETF bar has no previous close
    assert src[days[9]] == "proxy" and src[days[11]] == "fmetf"
    assert c["level"][0] == 1.0 and c["ret"][0] == 0.0
    assert np.allclose(c["level"].to_numpy(), np.cumprod(1 + c["ret"].to_numpy()))
    assert c["ret"][12] == pytest.approx(0.02)


def test_chain_uses_proxy_on_fmetf_gap_days():
    days = _weekdays(date(2020, 1, 1), date(2020, 1, 31))
    f_days = [d for d in days if d != days[12]]          # FMETF has no bar on days[12]
    f = pl.DataFrame({"day": f_days, "close": [100.0 + i for i in range(len(f_days))]})
    c = B.chain(_proxy(days), f, days)
    src = dict(zip(c["day"].to_list(), c["source"].to_list(), strict=True))
    assert src[days[12]] == "proxy" and src[days[13]] == "proxy"    # gap day and day after
    assert src[days[11]] == "fmetf" and src[days[14]] == "fmetf"
    assert c["day"].is_sorted() and c["day"].n_unique() == c.height


def test_chain_without_fmetf_is_all_proxy():
    days = _weekdays(date(2020, 1, 1), date(2020, 1, 10))
    c = B.chain(_proxy(days), None)
    assert set(c["source"]) == {"proxy"} and c.height == len(days)


# ---- build ------------------------------------------------------------------

def test_build_writes_schema(tmp_path):
    root = fixtures.build(tmp_path)
    f = pl.DataFrame({"day": _weekdays(date(2013, 12, 2), date(2020, 12, 31))}).with_columns(
        (100.0 * (1.0004 ** pl.int_range(pl.len()))).alias("close"))
    df = B.build(root, fmetf=f, use_network=False)
    path = root / TRUTH_DIR / BENCHMARK
    assert path.exists()
    on_disk = pl.read_parquet(path)
    assert on_disk.schema == pl.Schema(B.SCHEMA)
    assert on_disk.equals(df)
    assert set(on_disk["source"]) == {"proxy", "fmetf"}
    assert on_disk["day"].is_sorted() and on_disk["level"][0] == 1.0
    assert on_disk.filter(pl.col("day") < date(2013, 12, 3))["source"].unique().to_list() == [
        "proxy"]
    assert on_disk["ret"].is_not_null().all() and on_disk["level"].is_finite().all()


def test_tracking_reports_overlap_only():
    days = _weekdays(date(2014, 1, 1), date(2023, 3, 31))
    rng = np.random.default_rng(1)
    p = pl.DataFrame({"day": days, "ret": rng.normal(0, 0.01, len(days))})
    f = pl.DataFrame({"day": days, "close": 100 * np.cumprod(1 + p["ret"].to_numpy()
                                                           + rng.normal(0, 0.002, len(days)))})
    t = B.tracking(p, B.chain(p, f))
    assert t["last"] <= date(2022, 12, 31)
    assert 0.9 < t["corr"] < 1.0 and 0.0 < t["te"] < 0.1
    assert t["years"][0][0] == 2014
