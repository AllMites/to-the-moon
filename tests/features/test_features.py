from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ttm.data import fixtures, store
from ttm.features import FEATURES, JevFeatures, build_features, feature_table


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixtures.build(tmp_path_factory.mktemp("store"))


def _news(seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2012, 1, 1)
    ts = [start + timedelta(hours=6 * i) for i in range(9 * 365 * 4)]
    return pl.DataFrame({"published_at": ts, "source": "x", "tone": rng.normal(0, 3, len(ts)),
                         "goldstein": None, "themes": ""},
                        schema_overrides={"goldstein": pl.Float64})


def _mutate_future(root, dst, day):
    """Copy the store, scrambling every row not knowable on `day`."""
    dst.mkdir(exist_ok=True)
    for name, key in ((store.BARS, "day"), (store.MACRO, "period")):
        df = pl.read_parquet(root / name)
        late = (pl.col("as_of") > day) | (pl.col(key) > day)
        cols = ["open", "high", "low", "close", "volume"] if name == store.BARS else ["value"]
        df = df.with_columns([pl.when(late).then(pl.col(c) * 3.7 + 1).otherwise(pl.col(c)).alias(c)
                              for c in cols])
        df.write_parquet(dst / name)
    (dst / store.LISTINGS).write_bytes((root / store.LISTINGS).read_bytes())
    return dst


def test_columns_and_listing():
    assert len(FEATURES) == len(set(FEATURES))
    assert not any("pe" == f or "valuation" in f for f in FEATURES)


def test_future_rows_do_not_change_features(root, tmp_path):
    rng = np.random.default_rng(11)
    days = fixtures.trading_days(date(2014, 6, 1), date(2019, 12, 1))
    news = _news()
    for i in range(12):
        d = days[int(rng.integers(len(days)))]
        sym = ["AAA", "BBB", "CCC", "PSEI"][i % 4]
        alt = _mutate_future(root, tmp_path / f"m{i}", d)
        cutoff = datetime.combine(d, datetime.min.time()).replace(hour=8)
        news2 = news.with_columns(pl.when(pl.col("published_at") > cutoff)
                                  .then(pl.col("tone") + 50).otherwise(pl.col("tone")).alias("tone"))
        assert build_features(sym, d, root=root, news=news) == \
            build_features(sym, d, root=alt, news=news2)


def test_as_of_after_day_is_ignored_and_earlier_as_of_hides_data(root, tmp_path):
    d = date(2017, 3, 15)
    base = build_features("AAA", d, root=root)
    assert build_features("AAA", d, as_of=d + timedelta(days=30), root=root) == base
    early = d - timedelta(days=20)
    alt = _mutate_future(root, tmp_path / "e", early)
    assert build_features("AAA", d, as_of=early, root=root) == \
        build_features("AAA", d, as_of=early, root=alt)


def test_tz_aware_and_naive_news_agree(root):
    news = _news()
    aware = news.with_columns(pl.col("published_at").dt.replace_time_zone("UTC"))
    d = date(2016, 5, 10)
    assert build_features("AAA", d, root=root, news=news) == \
        build_features("AAA", d, root=root, news=aware)
    manila = news.with_columns(
        pl.col("published_at").dt.replace_time_zone("UTC").dt.convert_time_zone("Asia/Manila"))
    assert build_features("AAA", d, root=root, news=manila) == \
        build_features("AAA", d, root=root, news=news)


def test_news_null_before_coverage_and_without_news(root):
    news = _news()
    early = build_features("AAA", date(2012, 6, 1), root=root, news=news)
    assert all(early[k] is None for k in
               ("news_tone_7", "news_n_7", "news_tone_30", "news_n_30", "news_tone_chg"))
    none = build_features("AAA", date(2016, 6, 1), root=root)
    assert none["news_n_7"] is None and none["news_tone_30"] is None
    late = build_features("AAA", date(2016, 6, 1), root=root, news=news)
    assert late["news_n_7"] > 0 and late["news_tone_chg"] is not None
    # covered but empty window: count 0, tone null
    empty = news.filter(pl.col("published_at") < datetime(2016, 1, 1))
    z = build_features("AAA", date(2016, 6, 1), root=root, news=empty)
    assert z["news_n_7"] == 0.0 and z["news_tone_7"] is None and z["news_tone_chg"] is None


def test_news_null_before_gdelt2_even_with_rows(root):
    # 2013-04 to 2015-02 is GKG 1.0 only (daily, not loaded): unknown, never "no news"
    news = _news()
    for d in (date(2014, 6, 2), date(2015, 2, 25)):
        f = build_features("AAA", d, root=root, news=news)
        assert f["news_n_7"] is None and f["news_tone_7"] is None
    f = build_features("AAA", date(2015, 2, 26), root=root, news=news)
    assert f["news_n_7"] > 0 and f["news_tone_30"] is None  # 30-day window not covered yet


def test_market_nulls_on_short_history_and_unknown_symbol(root):
    f = build_features("CCC", date(2012, 6, 10), root=root)  # IPO 2012-06-01
    assert f["mom_5"] is not None and f["mom_252"] is None and f["dd_252"] is None
    g = build_features("NOPE", date(2016, 6, 1), root=root)
    assert g["mom_5"] is None and g["bsp_rate"] is not None


def test_values_sane(root):
    f = build_features("AAA", date(2018, 6, 1), root=root)
    assert f["dd_252"] <= 0 and f["vol_21"] > 0 and f["vix"] > 0
    assert all(f[k] is not None for k in FEATURES if not k.startswith("news"))


def test_deterministic_and_table(root):
    syms = ["BBB", "AAA"]
    days = [date(2016, 6, 1), date(2016, 6, 2)]
    a = feature_table(syms, days, root=root, news=_news())
    b = feature_table(list(reversed(syms)), list(reversed(days)), root=root, news=_news())
    assert a.equals(b)
    assert a.columns == ["symbol", "day", *FEATURES]
    assert a.height == 4 and a["symbol"].to_list() == ["AAA", "AAA", "BBB", "BBB"]


def _table_per_row(symbols, days, as_of=None, **kw) -> pl.DataFrame:
    """The pre-optimisation feature_table: one build_features call per row."""
    rows = [{"symbol": s, "day": d, **build_features(s, d, as_of, **kw)}
            for s in sorted(symbols) for d in sorted(days)]
    schema = {"symbol": pl.Utf8, "day": pl.Date, **dict.fromkeys(FEATURES, pl.Float64)}
    return pl.DataFrame(rows, schema=schema)


@pytest.mark.parametrize("as_of", [None, date(2016, 6, 20)])
def test_feature_table_equals_per_row_path(root, as_of):
    rng = np.random.default_rng(5)
    all_days = fixtures.trading_days(date(2010, 1, 4), date(2020, 12, 31))
    days = sorted({all_days[int(i)] for i in rng.integers(len(all_days), size=25)})
    days += [date(2012, 6, 1), date(2016, 6, 1), date(2016, 6, 1)]  # IPO day, a duplicate
    days += [d for d in all_days if date(2016, 5, 30) <= d <= date(2016, 8, 5)]  # CPI revision
    days += [d for d in all_days if date(2014, 5, 1) <= d <= date(2014, 5, 20)]  # bar fix
    syms = [*fixtures.SPECS, "NOPE", "AAA"]  # every fixture name, an unknown, a duplicate
    fast = feature_table(syms, days, as_of, root=root, news=_news())
    slow = _table_per_row(syms, days, as_of, root=root, news=_news())
    assert fast.height == len(syms) * len(days)
    assert fast.equals(slow)


def test_feature_table_sees_bar_corrections_only_after_their_as_of(root, tmp_path):
    """Correction rows: the table must pick the newest revision with as_of <= the row's as_of."""
    dst = tmp_path / "corr"
    dst.mkdir()
    for name in (store.BARS, store.MACRO, store.LISTINGS):
        (dst / name).write_bytes((root / name).read_bytes())
    bars = pl.read_parquet(dst / store.BARS)
    fixed = bars.filter((pl.col("symbol") == "AAA")
                        & pl.col("day").is_between(date(2015, 3, 2), date(2015, 3, 6)))
    store.save_bars(fixed.with_columns(pl.col("close") * 1.5,
                                       pl.col("as_of") + timedelta(days=60)), dst)
    days = [date(2015, 3, 6), date(2015, 4, 1), date(2015, 6, 1), date(2015, 9, 1)]
    for as_of in (None, date(2015, 5, 1)):
        fast = feature_table(["AAA", "BBB"], days, as_of, root=dst)
        assert fast.equals(_table_per_row(["AAA", "BBB"], days, as_of, root=dst))
    assert not feature_table(["AAA"], days, root=dst).equals(feature_table(["AAA"], days,
                                                                           root=root))


def test_cpi_yoy_matches_by_calendar_month_with_month_end_periods(tmp_path):
    ends = [date(2020, 1, 31), date(2020, 2, 29), date(2021, 1, 31), date(2021, 2, 28)]
    store.save_macro(pl.DataFrame({"series": "PH_CPI", "period": ends,
                                   "value": [100.0, 101.0, 105.0, 107.0],
                                   "as_of": [d + timedelta(days=10) for d in ends],
                                   "source": "t"},
                                  schema=store.MACRO_SCHEMA), tmp_path)
    f = build_features("X", date(2021, 3, 15), root=tmp_path)
    # Feb 2021 (107) vs Feb 2020 (101): the dates differ (28 vs 29), the month matches.
    assert f["cpi_yoy"] == pytest.approx(107.0 / 101.0 - 1)


def test_jev_off_by_default(monkeypatch):
    monkeypatch.delenv("TTM_JEV_API_KEY", raising=False)
    with pytest.raises(NotImplementedError):
        JevFeatures(["q"])
    monkeypatch.setenv("TTM_JEV_API_KEY", "x")
    with pytest.raises(NotImplementedError):
        JevFeatures(["q"]).score(pl.DataFrame())


def test_feature_table_never_looks_across_a_corporate_action_break(root, tmp_path):
    """A 100x jump (decision 21) starts segment AAA#2; its long-window features stay null."""
    dst = tmp_path / "brk"
    dst.mkdir()
    for name in (store.MACRO, store.LISTINGS):
        (dst / name).write_bytes((root / name).read_bytes())
    brk = date(2015, 3, 2)
    bars = pl.read_parquet(root / store.BARS)
    px = ["open", "high", "low", "close"]
    bars = bars.with_columns([pl.when((pl.col("symbol") == "AAA") & (pl.col("day") >= brk))
                              .then(pl.col(c) * 100).otherwise(pl.col(c)).alias(c) for c in px])
    bars.write_parquet(dst / store.BARS)
    days = [d for d in fixtures.trading_days(date(2015, 2, 20), date(2015, 6, 30))]
    syms = ["AAA", "AAA#2", "BBB"]
    fast = feature_table(syms, days, root=dst)
    assert fast.equals(_table_per_row(syms, days, root=dst))
    after = fast.filter(pl.col("day") == days[days.index(brk) + 10])
    new = after.filter(pl.col("symbol") == "AAA#2").row(0, named=True)
    assert new["mom_5"] is not None and abs(new["mom_5"]) < 1  # not the 99x jump
    assert new["mom_63"] is None and new["vol_63"] is None  # < 63 bars inside the segment
    old = after.filter(pl.col("symbol") == "AAA").row(0, named=True)
    assert old["mom_5"] is None or abs(old["mom_5"]) < 1
    assert abs(old["mom_21"]) < 1 and abs(old["mom_63"]) < 1  # old segment, no jump in it
