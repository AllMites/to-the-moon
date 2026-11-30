import io
import zipfile
from datetime import UTC, date, datetime

import polars as pl

from ttm.news import build

SLOT = datetime(2020, 1, 2, 0, 0, tzinfo=UTC)


def _row(stamp: str, loc: str, tone: str = "-2.5,1,3,4,5,6,7") -> str:
    f = [""] * 16
    f[1], f[3], f[8], f[10], f[15] = stamp, "inquirer.net", "ECON_STOCKMARKET,1;TAX,2", loc, tone
    return "\t".join(f)


def _zip(*rows: str) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.gkg.csv", "\n".join(rows))
    return b.getvalue()


def test_slots_rule():
    s = build.sample_slots(date(2020, 1, 1), date(2020, 1, 2))
    assert [(x.day, x.hour) for x in s] == [(1, 0), (1, 12), (1, 18), (2, 0), (2, 12), (2, 18)]
    full = build.sample_slots()
    assert full[0] == datetime(2015, 2, 19, tzinfo=UTC)
    assert len(full) == 3 * ((date(2026, 11, 27) - date(2015, 2, 19)).days + 1)


def test_parse_ph_only_and_published_at_never_after_slot():
    raw = _zip(
        _row("20200102000000", "1#Manila, Philippines#RP#RP00#14.6#121#-2"),
        _row("20200102001500", "1#Tokyo#JA#JA40#35#139#-1"),
        _row("20200102001500", "1#Cebu#RP#RP21#10#123#-3"),  # stamp later than the slot: clamped
    )
    df = build.parse_slot(raw, SLOT)
    assert df.height == 2
    assert (df["published_at"] <= SLOT).all()
    assert df["tone"].to_list() == [-2.5, -2.5]
    assert df.schema == pl.Schema(build.SCHEMA)


def _ph(stamp):
    return _zip(_row(stamp, "1#Manila#RP#RP00#1#1#-2"))


def test_resume_skips_done_and_retries_failed(tmp_path):
    slots = build.sample_slots(date(2020, 1, 2), date(2020, 1, 2))
    calls: list[str] = []
    bad = {"20200102120000"}

    def fetch(url):
        calls.append(url)
        key = url.rsplit("/", 1)[1][:14]
        if key in bad:
            raise OSError("boom")
        if key.endswith("180000"):
            return None  # 404 gap
        return _ph(key)

    def nosleep(_):
        return None

    out = tmp_path / "news.parquet"
    s1 = build.run(out, 2, False, fetch, slots, tries=2, sleep=nosleep)
    assert (s1[2020]["ok"], s1[2020]["failed"], s1[2020]["missing"]) == (1, 1, 1)
    assert pl.read_parquet(out).height == 1  # gaps are not filled

    calls.clear()
    bad.clear()
    s2 = build.run(out, 2, True, fetch, slots, tries=2, sleep=nosleep)
    assert len(calls) == 1 and "120000" in calls[0]  # only the failed slot is refetched
    assert (s2[2020]["ok"], s2[2020]["missing"], s2[2020]["failed"]) == (2, 1, 0)
    df = pl.read_parquet(out)
    assert df.height == 2 and df["published_at"].is_sorted()
    assert "| 2020 | 3 | 2 | 1 | 0 | 2 | 1 |" in build.render_markdown(s2)
