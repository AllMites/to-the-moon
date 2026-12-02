"""Benchmark series for track 2: FMETF (the PSEi index fund) with a liquid-names proxy before it.

Writes `<data root>/truth/benchmark.parquet` (day, ret, level, source). Run:
    uv run python -m ttm.truth.benchmark [--root DIR] [--refresh]

FMETF is listed on PSE EDGE under the ticker AETF (renamed "ATR FAMI Philippine Equity
Exchange Traded Fund, Inc.", formerly First Metro Philippine Equity ETF; company 649,
security 592). The company directory only lists it under sector "ETF". Its history starts
2013-12-02, so the proxy covers 2010 to 2013 and any gap.

Proxy (data up to each day only): at each month end take the `top_n` names with the highest
trailing `window`-bar median traded value, weight by that median with a `cap` per name, hold
buy-and-hold to the next month end. Names come from decision-21 segments (`seg_symbol`).

Chain: FMETF close-to-close return on days where FMETF has a bar on that day and the
previous market day, proxy return on every other day. `level` = 1.0 on the first row (the
first month end with a full window) and compounds the chained `ret`.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ttm.data import store
from ttm.data.fetch import EDGE, POLITE_SLEEP, ROW, http
from ttm.research.contracts import BENCHMARK, TRUTH_DIR

TOP_N = 30
WINDOW = 126
CAP = 0.15
RECENT_BARS = 5            # a selected name must have traded within this many market days
RAW_DIR = "raw/t2"
FMETF_NAME = "Philippine Equity Exchange Traded Fund"
FMETF_IDS = ("649", "592")  # fallback if the directory lookup fails: (company, security)
EXCLUDE = frozenset({"AETF"})   # the benchmark itself never sits in its own proxy

SCHEMA = {"day": pl.Date, "ret": pl.Float64, "level": pl.Float64, "source": pl.Utf8}


# ---- proxy ------------------------------------------------------------------

def capped_weights(values: np.ndarray, cap: float) -> np.ndarray:
    """Weights proportional to `values`, no weight above `cap`, summing to 1.

    Excess over the cap is pushed to the uncapped names pro rata until none exceeds it.
    With fewer than 1/cap names the cap cannot hold, so weights are equal.
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return v
    if cap * n < 1:
        return np.full(n, 1.0 / n)
    w = v / v.sum()
    capped = np.zeros(n, dtype=bool)
    for _ in range(n):
        over = (w > cap + 1e-15) & ~capped
        if not over.any():
            break
        capped |= over
        w[capped] = cap
        free = ~capped
        w[free] = v[free] / v[free].sum() * (1.0 - cap * capped.sum())
    return w


def _ffill(a: np.ndarray) -> np.ndarray:
    """Forward fill NaN along axis 0."""
    idx = np.where(np.isnan(a), 0, np.arange(a.shape[0])[:, None])
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = np.take_along_axis(a, idx, axis=0)
    first = ~np.isnan(a)
    seen = np.maximum.accumulate(first, axis=0)
    return np.where(seen, out, np.nan)


def market_days(bars: pl.DataFrame) -> list[date]:
    """Days with at least a quarter of the median daily symbol count (drops stray days)."""
    per = bars.group_by("day").agg(pl.col("seg_symbol").n_unique().alias("n"))
    floor = per["n"].median() * 0.25
    return per.filter(pl.col("n") >= floor).sort("day")["day"].to_list()


def proxy_returns(bars: pl.DataFrame, top_n: int = TOP_N, window: int = WINDOW,
                  cap: float = CAP, exclude: frozenset[str] = EXCLUDE) -> pl.DataFrame:
    """Daily proxy return `day, ret` from classified bars (`store.classify` output).

    Needs columns seg_symbol, symbol, day, close, value. The weights chosen at month end M
    use bars dated <= M only, and the first return is the day after the first month end with
    a full window, so earlier days are absent. Days of the market calendar inside a held
    month with no usable return are absent too.
    """
    bars = bars.filter(~pl.col("symbol").is_in(list(exclude))).sort(["seg_symbol", "day"])
    cal = market_days(bars)
    if len(cal) < 2:
        return pl.DataFrame(schema={"day": pl.Date, "ret": pl.Float64})
    cidx = {d: i for i, d in enumerate(cal)}
    calf = pl.DataFrame({"day": cal}).with_columns(
        (pl.col("day").dt.year() * 100 + pl.col("day").dt.month()).alias("ym"))
    me = (calf.group_by("ym").agg(pl.col("day").max().alias("me"), pl.col("day").len().alias("n"))
              .sort("ym"))
    month_ends = me["me"].to_list()
    me_pos = [cidx[d] for d in month_ends]

    med = bars.with_columns(
        pl.col("value").rolling_median(window, min_samples=window).over("seg_symbol").alias("med"),
        (pl.col("day").dt.year() * 100 + pl.col("day").dt.month()).alias("ym"))
    last = (med.filter(pl.col("day").is_in(cal))
               .group_by(["seg_symbol", "ym"]).agg(pl.all().sort_by("day").last())
               .join(me.select("ym", "me"), on="ym"))
    cal_pos = pl.DataFrame({"day": cal, "pos": list(range(len(cal)))})
    last = (last.join(cal_pos, on="day").join(cal_pos.rename({"day": "me", "pos": "me_pos"}),
                                              on="me")
                .filter(pl.col("med").is_not_null() & (pl.col("med") > 0)
                        & (pl.col("pos") > pl.col("me_pos") - RECENT_BARS)))
    picks = (last.sort(["ym", "med", "seg_symbol"], descending=[False, True, False])
                 .group_by("ym", maintain_order=True).head(top_n))
    syms = sorted(picks["seg_symbol"].unique().to_list())
    if not syms:
        return pl.DataFrame(schema={"day": pl.Date, "ret": pl.Float64})
    sidx = {s: j for j, s in enumerate(syms)}

    px = np.full((len(cal), len(syms)), np.nan)
    sub = bars.filter(pl.col("seg_symbol").is_in(syms) & pl.col("day").is_in(cal))
    px[[cidx[d] for d in sub["day"].to_list()],
       [sidx[s] for s in sub["seg_symbol"].to_list()]] = sub["close"].to_numpy()
    px = _ffill(px)
    r = np.zeros_like(px)
    r[1:] = px[1:] / px[:-1] - 1.0
    r = np.nan_to_num(r, nan=0.0)   # no bar yet / no price: no return

    by_ym = {k[0]: g for k, g in picks.partition_by("ym", as_dict=True).items()}
    ym_list = me["ym"].to_list()
    out_day: list[date] = []
    out_ret: list[float] = []
    for k in range(len(ym_list) - 1):
        g = by_ym.get(ym_list[k])
        if g is None or g.height == 0:
            continue
        t0, t1 = me_pos[k], me_pos[k + 1]
        cols = [sidx[s] for s in g["seg_symbol"].to_list()]
        w = capped_weights(g["med"].to_numpy(), cap)
        growth = np.cumprod(1.0 + r[t0 + 1:t1 + 1][:, cols], axis=0)
        val = growth @ w
        prev = np.concatenate([[1.0], val[:-1]])
        out_ret.extend((val / prev - 1.0).tolist())
        out_day.extend(cal[t0 + 1:t1 + 1])
    return pl.DataFrame({"day": out_day, "ret": out_ret},
                        schema={"day": pl.Date, "ret": pl.Float64})


# ---- FMETF from EDGE --------------------------------------------------------

def _cached(root: Path, name: str, refresh: bool, fetch) -> str:
    """Raw EDGE response cached under raw/t2/; the network is only hit on a miss."""
    path = root / RAW_DIR / name
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    text = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    time.sleep(POLITE_SLEEP)
    return text


def find_fmetf(root: Path, refresh: bool = False) -> dict:
    """Company and security id of FMETF (EDGE ticker AETF) from the directory's ETF sector."""
    body = ("pageNo=1&companyId=&keyword=&sortType=&dateSortType=DESC&cmpySortType=ASC"
            "&symbolSortType=ASC&sector=ETF&subsector=ALL")
    try:
        html = _cached(root, "etf_directory.html", refresh, lambda: http(
            f"{EDGE}/companyDirectory/search.ax", body.encode(),
            "application/x-www-form-urlencoded"))
        rows = [r for r in ROW.findall(html) if FMETF_NAME in r[2]]
    except RuntimeError:
        rows = []
    if len(rows) == 1:
        cmpy, sec, name, sym, _ = rows[0]
        return {"cmpy_id": cmpy, "security_id": sec, "name": name.strip(), "symbol": sym.strip()}
    return {"cmpy_id": FMETF_IDS[0], "security_id": FMETF_IDS[1], "name": FMETF_NAME,
            "symbol": "AETF"}


def fetch_fmetf(root: Path, refresh: bool = False) -> pl.DataFrame:
    """Full daily close history of FMETF from the EDGE chart endpoint: day, close."""
    info = find_fmetf(root, refresh)
    end = date.today()
    body = json.dumps({"cmpy_id": info["cmpy_id"], "security_id": info["security_id"],
                       "startDate": "01-01-1990", "endDate": end.strftime("%m-%d-%Y")}).encode()
    text = _cached(root, f"fmetf_chart_{info['cmpy_id']}_{info['security_id']}.json", refresh,
                   lambda: http(f"{EDGE}/common/DisclosureCht.ax", body, "application/json"))
    rows = []
    for r in json.loads(text).get("chartData", []):
        d = datetime.strptime(r["CHART_DATE"], "%b %d, %Y %H:%M:%S").date()
        close = float(r["CLOSE"])
        if close > 0:
            rows.append((d, close))
    return (pl.DataFrame(rows, schema={"day": pl.Date, "close": pl.Float64}, orient="row")
              .unique(subset="day", keep="last").sort("day"))


def fmetf_has_distributions(root: Path, refresh: bool = False) -> bool:
    """True if EDGE lists any dividend or rights record for FMETF (cached raw responses)."""
    info = find_fmetf(root, refresh)
    found = False
    for kind in ("Dividends", "Rights"):
        html = _cached(root, f"fmetf_{kind.lower()}_{info['cmpy_id']}.html", refresh,
                       lambda k=kind: http(
                           f"{EDGE}/companyPage/dividends_and_rights_list.ax?DividendsOrRights={k}",
                           urllib.parse.urlencode({"cmpy_id": info["cmpy_id"]}).encode(),
                           "application/x-www-form-urlencoded"))
        found |= "no data" not in html
    return found


# ---- chain ------------------------------------------------------------------

def chain(proxy: pl.DataFrame, fmetf: pl.DataFrame | None,
          calendar: list[date] | None = None) -> pl.DataFrame:
    """Chain proxy and FMETF into day, ret, level, source.

    `calendar` is the market-day list (default: proxy days plus FMETF days). On a day with
    an FMETF bar and an FMETF bar on the previous calendar day, ret is FMETF's close-to-close
    return (source "fmetf"); otherwise the proxy return (source "proxy"). Days with neither
    are dropped. The first row is the base: level 1.0, ret 0.0.
    """
    f = fmetf if fmetf is not None else pl.DataFrame(
        schema={"day": pl.Date, "close": pl.Float64})
    days = sorted(set(calendar or []) | set(proxy["day"].to_list()) | set(f["day"].to_list()))
    df = (pl.DataFrame({"day": days}, schema={"day": pl.Date})
            .join(proxy.rename({"ret": "p"}), on="day", how="left")
            .join(f, on="day", how="left").sort("day")
            .with_columns((pl.col("close") / pl.col("close").shift(1) - 1).alias("f")))
    df = df.with_columns(
        pl.when(pl.col("f").is_not_null()).then(pl.col("f")).otherwise(pl.col("p")).alias("ret"),
        pl.when(pl.col("f").is_not_null()).then(pl.lit("fmetf")).otherwise(pl.lit("proxy"))
          .alias("source"))
    df = df.filter(pl.col("ret").is_not_null())
    if df.is_empty():
        return pl.DataFrame(schema=SCHEMA)
    base = df.head(1).with_columns(pl.lit(0.0).alias("ret"))
    df = pl.concat([base, df.tail(df.height - 1)])
    df = df.with_columns((1.0 + pl.col("ret")).cum_prod().alias("level"))
    return df.select(list(SCHEMA)).cast(SCHEMA)


# ---- build ------------------------------------------------------------------

def build(root: Path, refresh: bool = False, fmetf: pl.DataFrame | None = None,
          use_network: bool = True) -> pl.DataFrame:
    """Compute the series from the store at `root` and write truth/benchmark.parquet."""
    ok, _ = store.classify(store._latest(root, date.today(), None))
    proxy = proxy_returns(ok)
    if fmetf is None and use_network:
        try:
            fmetf = fetch_fmetf(root, refresh)
        except (RuntimeError, ValueError, KeyError) as e:
            print(f"FMETF fetch failed ({e}); trying the store's AETF bars")
            fmetf = None
    if fmetf is None:
        own = ok.filter(pl.col("symbol") == "AETF").select("day", "close")
        fmetf = own if own.height else None
    df = chain(proxy, fmetf, market_days(ok))
    out = Path(root) / TRUTH_DIR
    out.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out / BENCHMARK)
    return df


def tracking(proxy: pl.DataFrame, series: pl.DataFrame, end: date = date(2022, 12, 31)
             ) -> dict:
    """Proxy versus FMETF over the days both exist, up to `end` (a chained `series`).

    Returns annualised tracking error (std of daily differences * sqrt(252)), correlation of
    daily returns, day count, and per calendar year the compounded return of each and the
    difference (proxy minus FMETF) as a list of (year, proxy, fmetf, diff).
    """
    f = series.filter((pl.col("source") == "fmetf") & (pl.col("day") <= end))
    j = f.select("day", pl.col("ret").alias("f")).join(
        proxy.rename({"ret": "p"}), on="day", how="inner").sort("day")
    if j.height < 3:
        return {"days": j.height}
    diff = j["p"] - j["f"]
    years = []
    for y, g in j.with_columns(pl.col("day").dt.year().alias("y")).group_by("y", maintain_order=True):
        p = float((1 + g["p"]).product() - 1)
        fm = float((1 + g["f"]).product() - 1)
        years.append((y[0], p, fm, p - fm))
    return {"days": j.height, "first": j["day"].min(), "last": j["day"].max(),
            "te": float(diff.std() * np.sqrt(252)), "corr": float(np.corrcoef(j["p"], j["f"])[0, 1]),
            "years": sorted(years)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(store.default_root()))
    ap.add_argument("--refresh", action="store_true", help="ignore the raw/t2 cache")
    ap.add_argument("--tracking", action="store_true",
                    help="also print proxy vs FMETF tracking over the overlap to 2022-12-31")
    a = ap.parse_args(argv)
    df = build(Path(a.root), a.refresh)
    if a.tracking:
        ok, _ = store.classify(store._latest(Path(a.root), date.today(), None))
        t = tracking(proxy_returns(ok), df)
        print({k: v for k, v in t.items() if k != "years"})
        for y in t.get("years", []):
            print("{} proxy {:+.4f} fmetf {:+.4f} diff {:+.4f}".format(*y))
    n_f = df.filter(pl.col("source") == "fmetf").height
    print(f"benchmark rows {df.height}: {df['day'].min()} to {df['day'].max()}, "
          f"fmetf {n_f}, proxy {df.height - n_f}, final level {df['level'][-1]:.4f}")


if __name__ == "__main__":
    main()
