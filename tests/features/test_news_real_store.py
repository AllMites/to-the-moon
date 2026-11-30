"""Pre-open rule on the REAL news store (data/news.parquet, decision 25), not a fixture.

News for decision day D must be published before the PSE open of D (01:30 UTC). The feature
cutoff is 08:00 UTC (ttm.features.build.NEWS_CUTOFF_UTC); on the real store, whose rows sit
only on the 00:00 / 12:00 / 18:00 UTC slots, both rules select the same rows. These tests pin
that: if the store layout or the cutoff changes so that post-open rows reach day D, they fail.
Skipped when the store is not built (it is gitignored).
"""
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ttm.features.build import NEWS, NEWS_START, NewsToneSignal, _news

STORE = Path(__file__).resolve().parents[2] / "data" / "news.parquet"
PRE_OPEN = time(1, 30)

pytestmark = pytest.mark.skipif(not STORE.exists(), reason="data/news.parquet not built")


@pytest.fixture(scope="module")
def news() -> pl.DataFrame:
    return pl.read_parquet(STORE, columns=["published_at", "tone"])


@pytest.fixture(scope="module")
def days() -> list[date]:
    rng = np.random.default_rng(7)
    span = (date(2026, 11, 27) - NEWS_START).days - 40
    return sorted(NEWS_START + timedelta(days=40 + int(i)) for i in rng.integers(span, size=25))


def _naive(news: pl.DataFrame) -> pl.DataFrame:
    return news.with_columns(pl.col("published_at").dt.convert_time_zone("UTC")
                             .dt.replace_time_zone(None))


def test_real_store_layout_is_utc_slots_only(news):
    assert news.schema["published_at"].time_zone == "UTC"
    t = news["published_at"].dt.strftime("%H:%M:%S").unique().sort().to_list()
    assert set(t) <= {"00:00:00", "12:00:00", "18:00:00"}, t


def test_real_store_features_use_only_pre_open_news(news, days):
    naive = _naive(news)
    bites = 0
    for d in days:
        open_d = datetime.combine(d, PRE_OPEN)
        pre = naive.filter(pl.col("published_at") < open_d)
        scrambled = naive.with_columns(pl.when(pl.col("published_at") >= open_d)
                                       .then(pl.col("tone") + 50).otherwise(pl.col("tone"))
                                       .alias("tone"))
        full = _news(naive, d, d)
        assert full == _news(pre, d, d), d
        assert full == _news(scrambled, d, d), d
        assert full["news_n_7"] is not None and full["news_n_7"] > 0, d
        sig = NewsToneSignal(news)(None, d)
        assert sig == NewsToneSignal(scrambled)(None, d), d
        # the scramble has rows to bite on: same-day post-open slots exist
        bites += naive.filter(pl.col("published_at").is_between(
            open_d, datetime.combine(d, time(23, 59)))).height > 0
    assert bites >= len(days) // 2
    assert set(full) == set(NEWS)
