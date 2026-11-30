from datetime import UTC, datetime, timedelta, timezone

import polars as pl
import pytest

from ttm.news import SCHEMA, NewsUnavailable, load_news
from ttm.news.loader import parse_gkg2

S, E = datetime(2019, 12, 1, tzinfo=UTC), datetime(2020, 2, 1, tzinfo=UTC)


def test_fixture_loads_with_schema():
    df = load_news(S, E, datetime(2021, 1, 1, tzinfo=UTC))
    assert df.schema == pl.Schema(SCHEMA)
    assert df.height == 7
    assert df["published_at"].is_sorted()


@pytest.mark.parametrize(
    "as_of",
    [
        datetime(2020, 1, 2, 9, 29, 59, tzinfo=UTC),
        datetime(2020, 1, 2, 9, 30, tzinfo=UTC),
        datetime(2019, 12, 31, tzinfo=UTC),
        datetime(2020, 1, 3, 12, 30, tzinfo=UTC),
    ],
)
def test_no_row_after_as_of(as_of):
    df = load_news(S, E, as_of)
    assert (df["published_at"] <= as_of).all()
    # nothing at or before as_of is dropped
    assert df.height == load_news(S, E, E).filter(pl.col("published_at") <= as_of).height


def test_as_of_before_everything_is_empty():
    assert load_news(S, E, datetime(2019, 1, 1, tzinfo=UTC)).height == 0


def test_end_also_caps():
    df = load_news(S, datetime(2020, 1, 2, tzinfo=UTC), datetime(2030, 1, 1, tzinfo=UTC))
    assert (df["published_at"] <= datetime(2020, 1, 2, tzinfo=UTC)).all()  # no .max(): needs tzdata


def test_gdelt_before_v2_refuses_not_fabricates():
    with pytest.raises(NewsUnavailable):
        load_news(
            datetime(2010, 1, 1, tzinfo=UTC),
            datetime(2010, 1, 2, tzinfo=UTC),
            datetime(2010, 1, 2, tzinfo=UTC),
            source="gdelt",
        )


def test_parse_gkg2_keeps_ph_only():
    def row(loc, tone):
        f = [""] * 27
        f[1], f[3], f[8], f[10], f[15] = "20200102093000", "x.ph", "ECON_A,1;ECON_B,9", loc, tone
        return "\t".join(f)

    out = parse_gkg2(row("1#Manila#RP#RP#", "-2.5,1,3.5") + "\n" + row("1#Paris#FR#FR#", "1,1,1"))
    assert out.height == 1
    assert out["tone"][0] == -2.5
    assert out["themes"][0] == "ECON_A;ECON_B"
    assert out["goldstein"][0] is None


def test_manila_as_of_does_not_leak_later_news():
    manila = timezone(timedelta(hours=8))
    # 2020-01-02 17:30 Manila == 09:30 UTC; naive reading would expose 8 more hours
    as_of = datetime(2020, 1, 2, 17, 30, tzinfo=manila)
    df = load_news(S, E, as_of)
    assert df["published_at"].dtype == pl.Datetime("us", "UTC")
    assert (df["published_at"] <= as_of.astimezone(UTC)).all()
    assert df.height == load_news(S, E, as_of.astimezone(UTC)).height
    naive_as_utc = load_news(S, E, datetime(2020, 1, 2, 17, 30))
    assert naive_as_utc.height > df.height  # the fixture has rows inside the 8-hour window
