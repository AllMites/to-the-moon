"""Decision 21: corporate-action breaks cut a series; zero prices are dropped."""
from datetime import date, timedelta

import polars as pl
import pytest

from ttm.data import fixtures, load_bars, segments, store, universe
from ttm.data.quality import main, quality_report

LISTED = date(2000, 1, 3)
BREAK_DAY = date(2020, 1, 13)


def _days(n: int, start: date = date(2020, 1, 1)) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _bars(sym: str, closes: list[float], days: list[date]) -> pl.DataFrame:
    return pl.DataFrame([(sym, d, c, c, c, c, 1.0, c, d, "t")
                         for d, c in zip(days, closes, strict=True)],
                        schema=list(store.BAR_SCHEMA), orient="row")


@pytest.fixture()
def root(tmp_path):
    days = _days(20)
    i = days.index(BREAK_DAY)
    jump = [0.04] * i + [4.0] * (len(days) - i)            # 100x reverse split
    zero = [1.0] * 5 + [0.0] + [1.0] * 4                   # one zero-price bar
    spike = [10.0] * 3 + [100.0] + [10.5] * 6              # bad print, reversed next day
    store.save_bars(pl.concat([_bars("JMP", jump, days), _bars("ZER", zero, days[:10]),
                               _bars("SPK", spike, days[:10])]), tmp_path)
    store.save_listings(pl.DataFrame(
        [(s, s, LISTED, None, "t") for s in ("JMP", "ZER", "SPK")],
        schema=store.LISTING_SCHEMA, orient="row"), tmp_path)
    return tmp_path


def test_100x_jump_splits_into_two_symbols(root):
    bars = load_bars(None, date(2020, 1, 1), date(2020, 12, 31), root=root)
    old, new = bars["JMP"], bars["JMP#2"]
    assert old[-1].day < BREAK_DAY == new[0].day
    assert all(b.delisted_on == BREAK_DAY for b in old)
    assert all(b.delisted_on is None for b in new)
    assert {b.close for b in old} == {0.04} and {b.close for b in new} == {4.0}  # not adjusted
    seg = segments(date(2020, 12, 31), root).filter(pl.col("base") == "JMP")
    assert seg.to_dicts() == [
        {"symbol": "JMP", "base": "JMP", "listed_on": LISTED, "delisted_on": BREAK_DAY,
         "reason": store.BREAK_REASON},
        {"symbol": "JMP#2", "base": "JMP", "listed_on": BREAK_DAY, "delisted_on": None,
         "reason": None}]
    confirmed = BREAK_DAY + timedelta(days=1)  # the bar after the jump confirms it
    assert "JMP" in universe(BREAK_DAY, root) and "JMP#2" not in universe(BREAK_DAY, root)
    assert "JMP" not in universe(confirmed, root) and "JMP#2" in universe(confirmed, root)


def test_segment_lookup_by_name_and_window(root):
    late = load_bars(["JMP", "JMP#2"], BREAK_DAY, date(2020, 12, 31), root=root)
    assert late["JMP"] == [] and late["JMP#2"][0].day == BREAK_DAY
    one = load_bars(["JMP#2"], BREAK_DAY, BREAK_DAY, as_of=date(2020, 12, 31), root=root)
    assert [b.symbol for b in one["JMP#2"]] == ["JMP#2"]


def test_break_unknown_before_its_bar_as_of(root):
    q = BREAK_DAY - timedelta(days=1)
    bars = load_bars(None, date(2020, 1, 1), date(2020, 12, 31), as_of=q, root=root)
    assert "JMP#2" not in bars
    assert bars["JMP"] and all(b.delisted_on is None for b in bars["JMP"])
    assert segments(q, root).filter(pl.col("base") == "JMP").height == 1
    # on the jump day the jump is pending (no next bar yet): one segment, no delisting
    at = load_bars(None, date(2020, 1, 1), BREAK_DAY, as_of=BREAK_DAY, root=root)
    assert "JMP#2" not in at and at["JMP"][-1].day == BREAK_DAY
    assert all(b.delisted_on is None for b in at["JMP"])
    # once the next bar is known the cut appears, for the same window
    nxt = BREAK_DAY + timedelta(days=1)
    after = load_bars(None, date(2020, 1, 1), q, as_of=nxt, root=root)
    assert all(b.delisted_on == BREAK_DAY for b in after["JMP"])


def test_threshold_is_configurable(root):
    bars = load_bars(["JMP"], date(2020, 1, 1), date(2020, 12, 31), root=root, threshold=1000)
    assert len(bars["JMP"]) == 20 and bars["JMP"][0].delisted_on is None


def test_zero_prices_dropped(root, caplog):
    with caplog.at_level("WARNING", logger="ttm.data"):
        rows = load_bars(["ZER"], date(2020, 1, 1), date(2020, 12, 31), root=root)["ZER"]
    assert len(rows) == 9 and all(b.close > 0 for b in rows)
    assert "zero or negative" in caplog.text


def test_reversed_spike_is_not_a_break(root):
    rows = load_bars(None, date(2020, 1, 1), date(2020, 12, 31), root=root)
    assert "SPK#2" not in rows and len(rows["SPK"]) == 10
    # before the reversal bar is known, the jump is pending and kept in place
    q = _days(10)[3]
    early = load_bars(None, date(2020, 1, 1), q, as_of=q, root=root)
    assert "SPK#2" not in early and early["SPK"][-1].close == 100.0


def test_quality_report_and_cli(root, tmp_path):
    rep = quality_report(root)
    assert [(b.symbol, b.day, b.new_symbol) for b in rep.breaks] == [
        ("JMP", BREAK_DAY, "JMP#2")]
    assert rep.breaks[0].ratio == pytest.approx(100)
    assert [(b.symbol, b.day) for b in rep.spikes] == [("SPK", _days(10)[3])]
    assert rep.zero_price_drops == [("ZER", _days(10)[5])]
    assert rep.per_year == {2020: {"breaks": 1, "spikes": 1, "zero_price_drops": 1}}
    out = tmp_path / "q.md"
    main(["--root", str(root), "--out", str(out)])
    assert "JMP#2" in out.read_text(encoding="utf-8")


def test_fixture_has_no_breaks(tmp_path):
    root = fixtures.build(tmp_path)
    rep = quality_report(root)
    assert rep.breaks == [] and rep.zero_price_drops == []
    syms = load_bars(None, fixtures.START, fixtures.END, root=root)
    assert not any("#" in s for s in syms)
