"""Offline parser tests for ttm.data.fetch (network stubbed)."""
import json
from datetime import date

import pytest

from ttm.data import fetch, load_macro, universe

DIRECTORY_HTML = """<tbody>
  <tr>
      <td><a href="#company" onclick="cmDetail('599','520');return false;">SM Investments</a></td>
      <td class="alignC"><a href="#company" onclick="cmDetail('599','520');return false;">SM</a></td>
      <td>Holding Firms</td>
      <td>Holding Firms</td>
      <td class="alignC">Mar 22, 2005</td>
    </tr>
</tbody>"""

CHART = {"chartData": [
    {"OPEN": 330.0, "VALUE": 66000.0, "CLOSE": 330.0, "CHART_DATE": "Aug 03, 2009 00:00:00",
     "HIGH": 332.5, "LOW": 325.0}]}

BIS_CPI = ("FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE\n"
           "M,PH,2020-01,100.0\nM,PH,2020-02,NaN\nM,PH,2020-03,101.0\n")


def fake_http(url, data=None, ctype=None, **_):
    if "companyDirectory" in url:
        return DIRECTORY_HTML if b"pageNo=1&" in data else "<tbody></tbody>"
    if "DisclosureCht" in url:
        return json.dumps(CHART)
    if "WS_LONG_CPI" in url:
        return BIS_CPI
    raise AssertionError(url)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(fetch, "http", fake_http)
    monkeypatch.setattr(fetch, "POLITE_SLEEP", 0)


def test_edge_pipeline(offline, tmp_path):
    rep = fetch.fetch_pse(None, None, tmp_path)
    assert (len(rep.ok), rep.failed) == (1, [])  # was an int count; now a FetchReport
    assert universe(date(2005, 3, 22), root=tmp_path) == ["SM"]
    assert universe(date(2005, 3, 21), root=tmp_path) == []
    bar = fetch.edge_bars("SM", "599", "520").row(0, named=True)
    assert bar["as_of"] == bar["day"] == date(2009, 8, 3)
    assert bar["volume"] == pytest.approx(200.0)  # value / close


def test_cpi_lagged_and_nan_dropped(offline, tmp_path):
    from ttm.data import store
    store.save_macro(fetch.MACRO_JOBS["PH_CPI"](), tmp_path)
    pts = load_macro(["PH_CPI"], as_of=date(2020, 2, 10), root=tmp_path)["PH_CPI"]
    assert [p.period for p in pts] == [date(2020, 1, 1)]
    assert pts[0].as_of == date(2020, 2, 10)
    later = load_macro(["PH_CPI"], as_of=date(2021, 1, 1), root=tmp_path)["PH_CPI"]
    assert [p.period for p in later] == [date(2020, 1, 1), date(2020, 3, 1)]


def _flaky_http(url, data=None, ctype=None, **_):
    if "DisclosureCht" in url:
        raise RuntimeError("fetch failed after 4 tries")
    return fake_http(url, data, ctype)


def test_failed_symbol_is_loud(offline, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "http", _flaky_http)
    with pytest.raises(fetch.FetchIncomplete) as ei:
        fetch.fetch_pse(None, None, tmp_path)
    assert [n for n, _ in ei.value.report.failed] == ["SM"]
    rep = fetch.fetch_pse(None, None, tmp_path, allow_partial=True)
    assert rep.ok == [] and [n for n, _ in rep.failed] == ["SM"]


def test_failed_macro_series_is_loud(offline, tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("down")
    monkeypatch.setattr(fetch, "MACRO_JOBS", {"PH_CPI": fetch.MACRO_JOBS["PH_CPI"], "VIX": boom})
    with pytest.raises(fetch.FetchIncomplete) as ei:
        fetch.fetch_macro(tmp_path)
    assert ei.value.report.ok == ["PH_CPI"]
    assert [n for n, _ in ei.value.report.failed] == ["VIX"]
    assert fetch.fetch_macro(tmp_path, allow_partial=True).failed[0][0] == "VIX"
