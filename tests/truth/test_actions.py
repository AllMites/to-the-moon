"""Lane T1: corporate actions and the total-return frame, on hand-made frames (no network)."""
from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl
import pytest

from ttm.data import store
from ttm.truth import actions as act
from ttm.truth import adjust

D0 = date(2020, 1, 6)


def days(n: int) -> list[date]:
    return [D0 + timedelta(days=i) for i in range(n)]


def write_bars(root, series: dict[str, list[float]]) -> list[date]:
    rows = []
    for sym, closes in series.items():
        for d, c in zip(days(len(closes)), closes, strict=True):
            rows.append((sym, d, c, c, c, c, 1000.0 / c, 1000.0, d, "test"))
    store.save_bars(pl.DataFrame(rows, schema=list(store.BAR_SCHEMA), orient="row"), root)
    store.save_listings(pl.DataFrame([(s, s, D0, None, "test") for s in series],
                                     schema=list(store.LISTING_SCHEMA), orient="row"), root)
    return days(max(len(c) for c in series.values()))


def write_actions(root, rows: list[tuple]) -> None:
    p = act.actions_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=act.SCHEMA, orient="row").write_parquet(p)


def series(df: pl.DataFrame, sym: str, col: str = "ret") -> list[float]:
    return df.filter(pl.col("symbol") == sym).sort("day")[col].to_list()


def test_cash_dividend_adds_to_ex_date_return(tmp_path):
    d = write_bars(tmp_path, {"AAA": [10.0, 10.0, 9.5, 9.5]})
    write_actions(tmp_path, [("AAA", d[2], "cash_div", None, 0.5, d[0], "t")])
    ret = series(adjust.returns(tmp_path), "AAA")
    assert math.isnan(ret[0])
    assert ret[1] == pytest.approx(0.0)
    assert ret[2] == pytest.approx(0.0)          # (9.5 + 0.5) / 10 - 1
    assert ret[3] == pytest.approx(0.0)
    oret = series(adjust.returns(tmp_path), "AAA", "oret")
    assert oret[2] == pytest.approx(0.0)


def test_split_break_is_stitched(tmp_path):
    # 10-for-1 split: price 10 -> 1.1 is a +10% day, not a -89% break
    d = write_bars(tmp_path, {"SPL": [10.0, 10.0, 1.1, 1.1, 1.2]})
    assert "SPL#2" in store.segments(d[-1], tmp_path)["symbol"].to_list()
    write_actions(tmp_path, [("SPL", d[2], "split", 10.0, None, d[0], "t")])
    df = adjust.returns(tmp_path)
    assert df["symbol"].unique().to_list() == ["SPL"]
    ret = series(df, "SPL")
    assert ret[2] == pytest.approx(0.1)
    assert ret[4] == pytest.approx(1.2 / 1.1 - 1)
    _, brk = adjust.frame(tmp_path)
    assert brk["explained"].to_list() == [True]


def test_undated_split_lands_on_matching_break(tmp_path):
    d = write_bars(tmp_path, {"SPL": [10.0, 10.2, 9.9, 1.05, 1.0]})
    write_actions(tmp_path, [("SPL", None, "split", 10.0, None, d[0], "t")])
    df = adjust.returns(tmp_path)
    assert df["symbol"].unique().to_list() == ["SPL"]
    assert series(df, "SPL")[3] == pytest.approx(10.5 / 9.9 - 1)
    assert series(df, "SPL")[1] == pytest.approx(0.02)   # ordinary day untouched


def test_stock_dividend_rescales_without_break(tmp_path):
    # 60% stock dividend: 16 -> 10 is a 0% economic return (no decision-21 break)
    d = write_bars(tmp_path, {"STK": [16.0, 16.0, 10.0, 10.5]})
    write_actions(tmp_path, [("STK", d[2], "stock_div", 0.6, None, d[0], "t")])
    ret = series(adjust.returns(tmp_path), "STK")
    assert ret[2] == pytest.approx(0.0)
    assert ret[3] == pytest.approx(0.05)


def test_stock_dividend_explains_break(tmp_path):
    # 300% stock dividend: 40 -> 10.4 is +4%
    d = write_bars(tmp_path, {"STK": [40.0, 40.0, 10.4, 10.4]})
    write_actions(tmp_path, [("STK", d[2], "stock_div", 3.0, None, d[0], "t")])
    df = adjust.returns(tmp_path)
    assert df["symbol"].unique().to_list() == ["STK"]
    assert series(df, "STK")[2] == pytest.approx(0.04)


def test_unexplained_break_stays_cut(tmp_path):
    d = write_bars(tmp_path, {"BRK": [1.0, 1.0, 100.0, 101.0], "OTH": [5.0, 5.0, 5.0, 5.0]})
    # an action that does not explain the jump (wrong size) leaves the cut in place
    write_actions(tmp_path, [("BRK", d[2], "split", 2.0, None, d[0], "t")])
    df = adjust.returns(tmp_path)
    assert sorted(df["symbol"].unique().to_list()) == ["BRK", "BRK#2", "OTH"]
    assert df.filter(pl.col("symbol") == "BRK")["day"].to_list() == d[:2]
    ret2 = series(df, "BRK#2")
    assert math.isnan(ret2[0]) and ret2[1] == pytest.approx(0.01)
    assert store.segments(d[-1], tmp_path).filter(
        pl.col("base") == "BRK")["symbol"].to_list() == ["BRK", "BRK#2"]


def test_action_public_after_ex_date_is_ignored(tmp_path):
    d = write_bars(tmp_path, {"AAA": [10.0, 10.0, 9.5, 9.5], "SPL": [10.0, 10.0, 1.1, 1.1]})
    write_actions(tmp_path, [("AAA", d[2], "cash_div", None, 0.5, d[3], "late"),
                             ("SPL", d[2], "split", 10.0, None, d[3], "late")])
    df = adjust.returns(tmp_path)
    assert series(df, "AAA")[2] == pytest.approx(-0.05)
    assert "SPL#2" in df["symbol"].to_list()


def test_end_hides_actions_and_bars_after_end(tmp_path):
    d = write_bars(tmp_path, {"AAA": [10.0, 10.0, 9.5, 9.5]})
    write_actions(tmp_path, [("AAA", d[2], "cash_div", None, 0.5, d[2], "t")])
    full = series(adjust.returns(tmp_path), "AAA")
    cut = series(adjust.returns(tmp_path, end=d[2]), "AAA")
    assert cut == pytest.approx(full[:3], nan_ok=True)
    assert series(adjust.returns(tmp_path, start=d[2]), "AAA") == pytest.approx(
        full[2:], nan_ok=True)


def test_missing_actions_file_falls_back_to_store_segments(tmp_path):
    d = write_bars(tmp_path, {"BRK": [1.0, 1.0, 100.0, 101.0], "AAA": [10.0, 11.0, 9.9, 9.9]})
    assert act.load(tmp_path) is None
    df = adjust.returns(tmp_path)
    assert list(df.columns) == adjust.COLS
    assert sorted(df["symbol"].unique().to_list()) == sorted(
        store.segments(d[-1], tmp_path)["symbol"].to_list())
    ret = series(df, "AAA")
    assert math.isnan(ret[0]) and ret[1] == pytest.approx(0.1) and ret[2] == pytest.approx(-0.1)


# ---- parsers (EDGE markup, trimmed from real responses) ----------------------

DIV_PAGE = """<caption>Dividend Information</caption><tbody><tr>
    <td class="alignC">COMMON</td><td class="alignC">Cash</td>
    <td class="alignR">Php5.00</td><td class="alignC">Jul 16, 2026</td>
    <td class="alignC">Jul 17, 2026</td><td class="alignC">Jul 31, 2026</td>
    <td class="alignC"><a href="#viewer" onclick="openPopup('94c955dd7c7c5c70');return false;">C05077-2026</a></td>
  </tr><tr>
    <td class="alignC">COMMON</td><td class="alignC">Stock</td>
    <td class="alignR">60%</td><td class="alignC">Oct 19, 2026</td>
    <td class="alignC">Oct 20, 2026</td><td class="alignC">TBA</td>
    <td class="alignC"><a href="#viewer" onclick="openPopup('aa');return false;">C07032-2026</a></td>
  </tr></tbody>"""


def test_parse_dividend_rows():
    rows = act.parse_dividends(DIV_PAGE)
    assert [r["type"] for r in rows] == ["Cash", "Stock"]
    assert rows[0]["ex_date"] == date(2026, 7, 16) and rows[0]["edge_no"] == "94c955dd7c7c5c70"
    assert rows[1]["pay"] is None
    assert act.parse_cash("Php5.00") == 5.0 and act.parse_cash("P0.133/Share") == 0.133
    assert act.parse_cash("PhP 20.625") == 20.625 and act.parse_cash("US$0.05") is None
    assert act.parse_cash("COMMON AT P0.50 PER SHARE") == 0.5
    assert act.parse_cash("0.93") == 0.93 and act.parse_cash("CAD 0.485") is None
    assert act.parse_cash("Thirteen and 51/100 centavos (Php0.1351) per share") == 0.1351
    assert act.parse_cash("Thirty Centavos") is None
    assert act.parse_cash("PHP.002152384") == pytest.approx(0.002152384)
    assert act.parse_stock_pct("60%") == pytest.approx(0.6)


def test_parse_par_change_prefers_share_counts():
    body = ("<td>Previous Par Value</td><td>Php 1.00</td><td>New Par Value</td>"
            "<td>Php 0.10</td><td>Issued Shares</td><td>Type of Security /Stock Symbol</td>"
            "<td>Before</td><td>After</td><td>Common Share/COAL</td><td>4,000,000,004</td>"
            "<td>40,000,000,040</td>")
    assert act.parse_par_change(body) == (pytest.approx(10.0), "Issued Shares", (1.0, 0.1))
    par_only = body.replace("40,000,000,040", "4,000,000,004")
    assert act.parse_par_change(par_only)[:2] == (None, "par_only")
    # par cut 5x while shares go 2.5bn -> 8.5bn (new issue): not a split
    mixed = body.replace("Php 0.10", "Php 0.20").replace("4,000,000,004", "2,500,000,000")
    mixed = mixed.replace("40,000,000,040", "8,500,000,000")
    assert act.parse_par_change(mixed)[:2] == (None, "inconsistent")
