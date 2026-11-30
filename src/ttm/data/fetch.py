"""Download real data into the store. Network only; tests use ttm.data.fixtures.

Sources (verified 2026-11-30, see docs/data-sources.md):
- PSE EDGE: company directory (active listings + listing date) and per-security daily
  OHLC + traded value (chart endpoint). Active names only; history from about 2009.
- BIS SDMX API: PH policy rate (daily), PH CPI (monthly), PHP per USD (daily average).
- FRED CSV: VIX close, Brent spot.  Yahoo chart API: S&P 500 (^GSPC).

as_of rules (first date a Manila investor could know the value):
- PSE bar for day d: d (end of day).
- BSP policy rate effective on d: d (announced before it takes effect).
- PH CPI for month m: last day of m + CPI_LAG_DAYS (PSA publishes in the first week).
- PHP_USD daily average for d: d + 1.
- US series (S&P 500, VIX, Brent) for d: d + 1 (US close is after Manila close).

Usage: uv run python -m ttm.data.fetch [--limit N] [--symbols SM,ALI] [--skip-macro]
Respect PSE terms: personal, non-commercial use; data stays under data/ (gitignored).
"""
from __future__ import annotations

import argparse
import csv
import http.client
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

from ttm.data import store

UA = {"User-Agent": "Mozilla/5.0 (ttm-research-client)"}
EDGE = "https://edge.pse.com.ph"
CPI_LAG_DAYS = 10
POLITE_SLEEP = 1.0


def http(url: str, data: bytes | None = None, ctype: str | None = None,
         tries: int = 4, timeout: int = 60) -> str:
    """GET/POST with retry and backoff. Raises the last error after `tries`."""
    headers = dict(UA)
    if ctype:
        headers["Content-Type"] = ctype
    err: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except (OSError, http.client.HTTPException) as e:  # network flakiness: retry
            err = e
            time.sleep(2 ** i)
    raise RuntimeError(f"fetch failed after {tries} tries: {url}") from err


@dataclass
class FetchReport:
    """Outcome of a fetch run. `ok` names fetched, `failed` is (name, error) pairs."""
    ok: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    rows: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        bad = ", ".join(f"{n} ({e})" for n, e in self.failed)
        return f"{len(self.ok)} ok, {len(self.failed)} failed: {bad}"


class FetchIncomplete(RuntimeError):
    """Some symbols or series failed; `.report` has the full picture."""

    def __init__(self, report: FetchReport) -> None:
        super().__init__(report.summary())
        self.report = report


def _finish(report: FetchReport, allow_partial: bool) -> FetchReport:
    if report.failed and not allow_partial:
        raise FetchIncomplete(report)
    return report


# ---- PSE EDGE ---------------------------------------------------------------

ROW = re.compile(
    r"cmDetail\('(\d+)','(\d+)'\);return false;\">([^<]+)</a></td>\s*"
    r"<td[^>]*><a[^>]*>([^<]+)</a></td>\s*<td>[^<]*</td>\s*<td>[^<]*</td>\s*"
    r"<td[^>]*>([^<]+)</td>")


def edge_directory() -> list[dict]:
    """All companies EDGE lists today (active only): symbol, name, ids, listing date."""
    out, seen, page = [], set(), 1
    while page <= 50:
        body = (f"pageNo={page}&companyId=&keyword=&sortType=&dateSortType=DESC"
                "&cmpySortType=ASC&symbolSortType=ASC&sector=ALL&subsector=ALL").encode()
        html = http(f"{EDGE}/companyDirectory/search.ax", body,
                    "application/x-www-form-urlencoded")
        rows = [r for r in ROW.findall(html) if r[3].strip() not in seen]
        if not rows:  # past the last page EDGE returns nothing or repeats
            break
        for cmpy, sec, name, sym, listed in rows:
            seen.add(sym.strip())
            out.append({"cmpy_id": cmpy, "security_id": sec, "name": name.strip(),
                        "symbol": sym.strip(),
                        "listed_on": datetime.strptime(listed.strip(), "%b %d, %Y").date()})
        page += 1
        time.sleep(POLITE_SLEEP)
    return out


def edge_bars(symbol: str, cmpy_id: str, security_id: str,
              start: date = date(1990, 1, 1), end: date | None = None) -> pl.DataFrame:
    end = end or date.today()
    body = json.dumps({"cmpy_id": cmpy_id, "security_id": security_id,
                       "startDate": start.strftime("%m-%d-%Y"),
                       "endDate": end.strftime("%m-%d-%Y")}).encode()
    data = json.loads(http(f"{EDGE}/common/DisclosureCht.ax", body, "application/json"))
    rows = []
    for r in data.get("chartData", []):
        d = datetime.strptime(r["CHART_DATE"], "%b %d, %Y %H:%M:%S").date()
        close, value = float(r["CLOSE"]), float(r.get("VALUE") or 0.0)
        # EDGE gives traded value (PHP), not shares: volume is value / close (approximate)
        rows.append((symbol, d, float(r["OPEN"]), float(r["HIGH"]), float(r["LOW"]), close,
                     value / close if close else 0.0, value, d, "pse_edge"))
    return pl.DataFrame(rows, schema=list(store.BAR_SCHEMA), orient="row")


def fetch_pse(symbols: list[str] | None, limit: int | None, root: Path,
              allow_partial: bool = False) -> FetchReport:
    """Fetch bars per symbol. Failures are collected, never skipped silently: raises
    FetchIncomplete after trying every symbol unless allow_partial (report still lists them)."""
    directory = edge_directory()
    if not directory:
        raise RuntimeError("EDGE directory parse returned nothing; markup may have changed")
    store.save_listings(pl.DataFrame(
        [(c["symbol"], c["name"], c["listed_on"], None, "pse_edge") for c in directory],
        schema=list(store.LISTING_SCHEMA), orient="row"), root)
    chosen = [c for c in directory if symbols is None or c["symbol"] in symbols]
    if limit:
        chosen = chosen[:limit]
    report = FetchReport()
    for c in chosen:
        sym = c["symbol"]
        try:
            df = edge_bars(sym, c["cmpy_id"], c["security_id"])
        except (RuntimeError, ValueError, KeyError, TypeError) as e:
            print(f"FAILED {sym}: {e}", file=sys.stderr)
            report.failed.append((sym, str(e)))
            continue
        if df.height:
            store.save_bars(df, root)
        report.ok.append(sym)
        report.rows[sym] = df.height
        time.sleep(POLITE_SLEEP)
    return _finish(report, allow_partial)


# ---- Macro ------------------------------------------------------------------

def _month_end(d: date) -> date:
    nxt = date(d.year + 1, 1, 1) if d.month == 12 else date(d.year, d.month + 1, 1)
    return nxt - timedelta(days=1)


def bis(flow: str, key: str, series: str, lag) -> pl.DataFrame:
    text = http(f"https://stats.bis.org/api/v1/data/{flow}/{key}?format=csv&startPeriod=1990")
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        v = r.get("OBS_VALUE", "")
        if v in ("", "NaN"):
            continue
        p = r["TIME_PERIOD"]
        period = (date.fromisoformat(p + "-01") if len(p) == 7 else date.fromisoformat(p))
        rows.append((series, period, float(v), lag(period), "bis"))
    return pl.DataFrame(rows, schema=list(store.MACRO_SCHEMA), orient="row")


def fred(sid: str, series: str) -> pl.DataFrame:
    text = http(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
    rows = []
    for r in csv.reader(io.StringIO(text)):
        if not r or r[0] == "observation_date" or r[1] in ("", "."):
            continue
        d = date.fromisoformat(r[0])
        rows.append((series, d, float(r[1]), d + timedelta(days=1), "fred"))
    return pl.DataFrame(rows, schema=list(store.MACRO_SCHEMA), orient="row")


def yahoo_close(ticker: str, series: str) -> pl.DataFrame:
    q = urllib.parse.quote(ticker)
    data = json.loads(http(f"https://query1.finance.yahoo.com/v8/finance/chart/{q}"
                           "?period1=0&period2=9999999999&interval=1d"))
    res = data["chart"]["result"][0]
    closes = res["indicators"]["quote"][0]["close"]
    rows = []
    for t, c in zip(res.get("timestamp") or [], closes):
        if c is None:
            continue
        # exchange-local date: shift by the exchange gmtoffset before taking the date
        d = datetime.fromtimestamp(t + res["meta"].get("gmtoffset", 0), UTC).date()
        rows.append((series, d, float(c), d + timedelta(days=1), "yahoo"))
    return pl.DataFrame(rows, schema=list(store.MACRO_SCHEMA), orient="row")


MACRO_JOBS = {
    "BSP_RATE": lambda: bis("WS_CBPOL", "D.PH", "BSP_RATE", lambda d: d),
    "PH_CPI": lambda: bis("WS_LONG_CPI", "M.PH.628", "PH_CPI",
                          lambda d: _month_end(d) + timedelta(days=CPI_LAG_DAYS)),
    "PHP_USD": lambda: bis("WS_XRU", "D.PH.PHP.A", "PHP_USD", lambda d: d + timedelta(days=1)),
    "VIX": lambda: fred("VIXCLS", "VIX"),
    "OIL_BRENT": lambda: fred("DCOILBRENTEU", "OIL_BRENT"),
    "SP500": lambda: yahoo_close("^GSPC", "SP500"),
}


def fetch_macro(root: Path, allow_partial: bool = False) -> FetchReport:
    """Fetch every macro series; failures are collected and raised (see fetch_pse)."""
    report = FetchReport()
    for name, job in MACRO_JOBS.items():
        try:
            df = job()
        except (RuntimeError, ValueError, KeyError, IndexError, TypeError) as e:  # next source
            print(f"macro {name} FAILED: {e}", file=sys.stderr)
            report.failed.append((name, str(e)))
            continue
        store.save_macro(df, root)
        report.ok.append(name)
        report.rows[name] = df.height
    return _finish(report, allow_partial)


def import_delistings(path: Path, root: Path) -> int:
    """Add hand-checked delisted names from a CSV (symbol,name,listed_on,delisted_on,source).

    EDGE drops delisted companies, so these must come from PSE delisting notices or
    another cited source. Prices for them are not fetched (no free source found).
    """
    df = pl.read_csv(path, try_parse_dates=True)
    if df.filter(pl.col("delisted_on").is_null()).height:
        raise ValueError("every row in a delistings file needs delisted_on")
    store.save_listings(df, root)
    return df.height


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(store.default_root()))
    ap.add_argument("--symbols", default=None, help="comma list; default all active")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-macro", action="store_true")
    ap.add_argument("--skip-pse", action="store_true")
    ap.add_argument("--allow-partial", action="store_true",
                    help="report failed symbols/series instead of exiting non-zero")
    ap.add_argument("--delistings", default=None, help="CSV of cited delisted names")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.delistings:
        print("delisted names:", import_delistings(Path(a.delistings), root))
    syms = a.symbols.split(",") if a.symbols else None
    reports = []
    try:
        if not a.skip_pse:
            reports.append(("pse bars", fetch_pse(syms, a.limit, root, a.allow_partial)))
        if not a.skip_macro:
            reports.append(("macro", fetch_macro(root, a.allow_partial)))
    except FetchIncomplete as e:
        sys.exit(f"INCOMPLETE FETCH: {e}")
    for name, r in reports:
        print(f"{name}: {r.summary()}")


if __name__ == "__main__":
    main()
