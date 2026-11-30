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


def test_jev_off_by_default(monkeypatch):
    monkeypatch.delenv("TTM_JEV_API_KEY", raising=False)
    with pytest.raises(NotImplementedError):
        JevFeatures(["q"])
    monkeypatch.setenv("TTM_JEV_API_KEY", "x")
    with pytest.raises(NotImplementedError):
        JevFeatures(["q"]).score(pl.DataFrame())
