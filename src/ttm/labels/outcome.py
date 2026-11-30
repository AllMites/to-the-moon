"""Outcome labels for decisions: excess return vs a benchmark at 1y and 10y, after fees.

Definition, for a decision (symbol, day d, action, weight):
- Entry: the open of the symbol's first bar after d (the engine's next-open fill rule).
  Nothing on or before d is used except the benchmark close of the last trading day
  before entry, which is the start of the outcome window.
- Horizon end H = entry day + N calendar years (Feb 29 -> Feb 28).
- Exit: the close of the symbol's last bar on or before H. A delisted name is force
  liquidated at its last close on or before its delisting date (as the engine does) and
  the proceeds sit in cash at zero return until H. Delisted names are never dropped.
- Stock leg after fees: buy `notional` PHP at entry paying `fees.total(., "buy")`, sell at
  exit paying `fees.total(., "sell")` (commission minimum, VAT, PSE and SCCP fees, sales
  tax). net = (exit_gross - sell_fee) / (notional + buy_fee) - 1. `notional` is the PHP
  the decision actually trades: the runner passes portfolio value x |target weight -
  current weight| at the decision-day close, so the commission minimum bites small trades
  and not large ones. Without a per-decision notional, `LabelConfig.notional` is used.
- Benchmark leg (frictionless index): compounded daily index returns from the close of the
  last trading day before entry to the last calendar day <= H. The benchmark pays no fees
  on purpose: it is the passive market return the decision is measured against, so the
  label is the excess return net of the cost of making that trade. A benchmark with its own
  entry fee would net out most of that cost and hide the drag of frequent small trades.
- label = net - benchmark. label_risk = label / (std of daily excess returns over the
  window * sqrt(days in window)), an information-ratio style variant; null when the window
  has fewer than `min_obs` days or zero dispersion.
- Null (not extrapolated) when H is after the last day in the data, or when no bar after
  d exists to enter on.

The label describes holding the symbol from that decision's execution. It does not depend
on action, and on weight only through the traded notional (fees): for a buy a positive label is good, for a sell a positive label is the
excess return given up. Downstream code decides how to score each action.

Benchmark: `LabelConfig.benchmark` = "auto" (default) uses the PSEi series when its symbol
is present in the bars, else equal weight, recorded as benchmark = "equal_weight" ("EW"
is the config alias); "EW" forces an equal-weight, daily-rebalanced index of
every non-index name with a bar that day (delisted names count until they delist); any other
value is a symbol whose closes are the index. Free PSEi history is not available (see
docs/data-sources.md), so real-data runs fall back to EW.

DATA CAVEAT: real PSE prices start 2009-08-03 (PSE EDGE floor). A 10y label needs ten years
of data after entry, so on real data 10y labels exist only for decisions made through about
2015-2016 and are null afterwards. Nothing is extrapolated past the end of data; the null is
the honest answer. The fixture runs 2010-2020, so its 10y labels exist only for 2010 starts.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from ttm.contracts import Bar
from ttm.engine.fees import FeeModel

HORIZONS: dict[str, int] = {"1y": 1, "10y": 10}
INDEX_SYMBOLS: tuple[str, ...] = ("PSEI",)


@dataclass(frozen=True)
class LabelConfig:
    horizons: dict[str, int] = field(default_factory=lambda: dict(HORIZONS))  # name -> years
    benchmark: str = "auto"      # "auto" | "EW" | an index symbol present in the bars
    notional: float = 100_000.0  # PHP per trade, sets how much the commission minimum bites
    min_obs: int = 20            # minimum window days for the risk-adjusted variant
    index_symbols: tuple[str, ...] = INDEX_SYMBOLS  # never part of the EW universe
    stale_days: int = 30         # no bar this long before the data ends = stopped trading


def add_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # Feb 29
        return d.replace(year=d.year + years, day=28)


EW_NAME = "equal_weight"  # the benchmark name recorded in tables; "EW" is the config alias


def resolve_benchmark(bars_by_symbol: dict[str, list[Bar]], cfg: LabelConfig) -> str:
    if cfg.benchmark.lower() == "auto":
        for s in cfg.index_symbols:
            if bars_by_symbol.get(s):
                return s
        return "EW"
    if cfg.benchmark.upper() in ("EW", EW_NAME.upper()):
        return "EW"
    if not bars_by_symbol.get(cfg.benchmark):
        raise KeyError(f"benchmark symbol {cfg.benchmark!r} has no bars")
    return cfg.benchmark


def stopped_trading_warnings(bars_by_symbol: dict[str, list[Bar]],
                             cfg: LabelConfig | None = None) -> pl.DataFrame:
    """One row per non-index symbol that stops trading without a `delisted_on`.

    Its last bar is more than `cfg.stale_days` calendar days before the last day of the
    data. The labels already treat it as an exit at its last close (proceeds sit in cash),
    the same as a delisting; this flags it so the data gap is visible instead of silent.
    Columns: symbol, last_day, data_end, kind, detail.
    """
    cfg = cfg or LabelConfig()
    schema = {"symbol": pl.Utf8, "last_day": pl.Date, "data_end": pl.Date, "kind": pl.Utf8,
              "detail": pl.Utf8}
    live = {s: b for s, b in bars_by_symbol.items() if b}
    if not live:
        return pl.DataFrame(schema=schema)
    end = max(b.day for v in live.values() for b in v)
    rows = []
    for s in sorted(live):
        if s in cfg.index_symbols or any(b.delisted_on is not None for b in live[s]):
            continue
        last = max(b.day for b in live[s])
        if (end - last).days > cfg.stale_days:
            rows.append({"symbol": s, "last_day": last, "data_end": end,
                         "kind": "stopped_trading_no_delisting",
                         "detail": f"{s}: last bar {last}, no delisted_on; exit at last close"})
    return pl.DataFrame(rows, schema=schema)


def valid_bar(b: Bar) -> bool:
    """A bar is a price only if its open and close are finite and positive."""
    return all(math.isfinite(x) and x > 0 for x in (b.open, b.close))


def drop_invalid_bars(bars_by_symbol: dict[str, list[Bar]]
                      ) -> tuple[dict[str, list[Bar]], pl.DataFrame]:
    """(bars without invalid rows, one warning row per affected symbol).

    The real PSE EDGE export has rows with open = close = 0. They are not prices: as a close
    they make the equal-weight benchmark infinite (every label window over that day turns
    null) and as an entry price they divide by zero. They are dropped, never filled, and
    reported. Warning columns match `stopped_trading_warnings`.
    """
    schema = {"symbol": pl.Utf8, "last_day": pl.Date, "data_end": pl.Date, "kind": pl.Utf8,
              "detail": pl.Utf8}
    days = [b.day for v in bars_by_symbol.values() for b in v]
    end = max(days) if days else None
    out, rows = {}, []
    for s in sorted(bars_by_symbol):
        v = bars_by_symbol[s]
        bad = [b.day for b in v if not valid_bar(b)]
        out[s] = [b for b in v if valid_bar(b)] if bad else v
        if bad:
            rows.append({"symbol": s, "last_day": max(bad), "data_end": end,
                         "kind": "invalid_price_dropped",
                         "detail": f"{s}: {len(bad)} bars with open or close <= 0 dropped "
                                   f"({min(bad)}..{max(bad)})"})
    return out, pl.DataFrame(rows, schema=schema)


def _calendar(bars_by_symbol: dict[str, list[Bar]]) -> np.ndarray:
    days = {b.day.toordinal() for bars in bars_by_symbol.values() for b in bars}
    return np.array(sorted(days), dtype=np.int64)


def _closes_on(cal: np.ndarray, bars: list[Bar], cutoff: date | None = None) -> np.ndarray:
    """Closes on the calendar (NaN where no bar), dropping bars after `cutoff`."""
    out = np.full(len(cal), np.nan)
    for b in bars:
        if (cutoff is not None and b.day > cutoff) or not valid_bar(b):
            continue
        out[np.searchsorted(cal, b.day.toordinal())] = b.close
    return out


def _ffill(x: np.ndarray) -> np.ndarray:
    idx = np.where(np.isnan(x), 0, np.arange(len(x)))
    np.maximum.accumulate(idx, out=idx)
    return x[idx]  # leading NaNs map to x[0], which is NaN


def _cutoff(bars: list[Bar]) -> date | None:
    d = [b.delisted_on for b in bars if b.delisted_on is not None]
    return min(d) if d else None


def benchmark_returns(bars_by_symbol: dict[str, list[Bar]], cfg: LabelConfig | None = None
                      ) -> tuple[str, np.ndarray, np.ndarray]:
    """(name, calendar ordinals, daily return) for the configured benchmark.

    ret[t] is the return from calendar day t-1 to t (NaN at t=0 and before an index has
    data). Window returns are products of ret over the window only, so nothing outside the
    window can leak in, not even through floating point.
    """
    cfg = cfg or LabelConfig()
    name = resolve_benchmark(bars_by_symbol, cfg)
    cal = _calendar(bars_by_symbol)
    if name != "EW":
        c = _ffill(_closes_on(cal, bars_by_symbol[name]))
        return name, cal, c / np.concatenate([[np.nan], c[:-1]]) - 1.0
    rets = []
    for s in sorted(bars_by_symbol):
        if s in cfg.index_symbols or not bars_by_symbol[s]:
            continue
        c = _closes_on(cal, bars_by_symbol[s], _cutoff(bars_by_symbol[s]))
        prev = np.concatenate([[np.nan], _ffill(c)[:-1]])
        rets.append(c / prev - 1.0)  # NaN unless a bar today and an earlier bar
    if not rets:
        raise ValueError("EW benchmark needs at least one non-index symbol")
    m = np.vstack(rets)
    cnt = np.sum(~np.isnan(m), axis=0)
    mean = np.where(cnt > 0, np.nansum(m, axis=0) / np.maximum(cnt, 1), 0.0)
    mean[0] = np.nan
    return EW_NAME, cal, mean


def _label_symbol(bars: list[Bar], days: np.ndarray, notional: np.ndarray, cal: np.ndarray,
                  rb: np.ndarray, fees: FeeModel, cfg: LabelConfig) -> dict[str, np.ndarray]:
    """Labels for one symbol at decision-day ordinals `days`, trading `notional` PHP each."""
    cut = _cutoff(bars)
    bars = sorted((b for b in bars if valid_bar(b)), key=lambda b: b.day)
    if cut is not None:
        bars = [b for b in bars if b.day <= cut]
    n = len(days)
    out: dict[str, np.ndarray] = {"entry_day": np.full(n, -1, dtype=np.int64)}
    for h in cfg.horizons:
        for col in ("ret", "bench", "label", "label_risk"):
            out[f"{col}_{h}"] = np.full(n, np.nan)
    if not bars:
        return out
    sd = np.array([b.day.toordinal() for b in bars], dtype=np.int64)
    so = np.array([b.open for b in bars])
    sc = np.array([b.close for b in bars])

    # Daily stock returns on the calendar, flat (cash) after a forced liquidation.
    cs = _ffill(_closes_on(cal, bars))
    rs = np.nan_to_num(cs / np.concatenate([[np.nan], cs[:-1]]) - 1.0)

    j = np.searchsorted(sd, days, side="right")  # first own bar strictly after d
    ok = j < len(sd)
    jj = np.where(ok, j, 0)
    entry = sd[jj]
    out["entry_day"] = np.where(ok, entry, -1)
    gi = np.searchsorted(cal, entry)
    ok &= np.isfinite(notional) & (notional > 0)
    last_ord = cal[-1]
    for h, years in cfg.horizons.items():
        hz = np.array([add_years(date.fromordinal(int(x)), years).toordinal() for x in entry],
                      dtype=np.int64)
        ge = np.searchsorted(cal, hz, side="right") - 1
        stop = hz if cut is None else np.minimum(hz, cut.toordinal())
        k = np.maximum(np.searchsorted(sd, stop, side="right") - 1, jj)
        for i in np.flatnonzero(ok & (hz <= last_ord) & (gi >= 1)):
            a, b = gi[i], ge[i]
            n_i = float(notional[i])
            exit_gross = n_i * sc[k[i]] / so[jj[i]]
            net = (exit_gross - fees.total(float(exit_gross), "sell")) / (
                n_i + fees.total(n_i, "buy")) - 1.0
            rbw = rb[a:b + 1]
            bench = float(np.prod(1.0 + rbw)) - 1.0
            if not (np.isfinite(bench) and np.isfinite(net)):
                continue
            label = net - bench
            out[f"ret_{h}"][i], out[f"bench_{h}"][i], out[f"label_{h}"][i] = net, bench, label
            # Risk: first day is open->close of the entry bar, then close->close.
            ex = rs[a:b + 1] - rbw
            ex[0] = sc[jj[i]] / so[jj[i]] - 1.0 - rbw[0]
            if len(ex) >= cfg.min_obs:
                std = float(np.std(ex, ddof=1))
                if std > 1e-12:
                    out[f"label_risk_{h}"][i] = label / (std * np.sqrt(len(ex)))
    return out


def label_pairs(pairs: Iterable[tuple[str, date] | tuple[str, date, float]],
                bars_by_symbol: dict[str, list[Bar]],
                fees: FeeModel, cfg: LabelConfig | None = None) -> pl.DataFrame:
    """Labels for unique (symbol, decision day[, notional]) keys.

    A pair without a notional trades `cfg.notional`. Columns: symbol, day, notional,
    entry_day, benchmark, and per horizon h: ret_h (stock, after fees on `notional`),
    bench_h, label_h (excess), label_risk_h. Labels are null, never extrapolated, when the
    horizon runs past the end of data, and null when notional is not a positive number.
    """
    cfg = cfg or LabelConfig()
    name, cal, rb = benchmark_returns(bars_by_symbol, cfg)
    by_sym: dict[str, list[tuple[date, float]]] = {}
    keys = {(p[0], p[1], float(p[2]) if len(p) > 2 else float(cfg.notional)) for p in pairs}
    for s, d, n in sorted(keys, key=lambda t: (t[0], t[1], np.nan_to_num(t[2], nan=-1.0))):
        by_sym.setdefault(s, []).append((d, n))
    frames = []
    for s, dn in by_sym.items():
        if s not in bars_by_symbol:
            raise KeyError(f"no bars for decision symbol {s!r}")
        ds = [d for d, _ in dn]
        ns = np.array([n for _, n in dn], dtype=float)
        ords = np.array([d.toordinal() for d in ds], dtype=np.int64)
        cols = _label_symbol(bars_by_symbol[s], ords, ns, cal, rb, fees, cfg)
        entry = [date.fromordinal(int(x)) if x > 0 else None for x in cols.pop("entry_day")]
        df = pl.DataFrame({"symbol": [s] * len(ds), "day": ds, "notional": ns,
                           "entry_day": entry, **cols},
                          schema_overrides={"entry_day": pl.Date})
        frames.append(df)
    schema = {"symbol": pl.Utf8, "day": pl.Date, "notional": pl.Float64, "entry_day": pl.Date}
    for h in cfg.horizons:
        for col in ("ret", "bench", "label", "label_risk"):
            schema[f"{col}_{h}"] = pl.Float64
    out = pl.concat(frames) if frames else pl.DataFrame(schema=schema)
    out = out.with_columns(pl.col(pl.Float64).fill_nan(None))
    return out.with_columns(pl.lit(name).alias("benchmark"))


def label_decisions(decisions: pl.DataFrame, bars_by_symbol: dict[str, list[Bar]],
                    fees: FeeModel, cfg: LabelConfig | None = None) -> pl.DataFrame:
    """Left-join labels onto a decision frame with at least `symbol` and `day` columns.

    An optional `notional` column (PHP actually traded by each decision) sets the fees per
    row; without it every row trades `cfg.notional`.
    """
    cfg = cfg or LabelConfig()
    if "notional" in decisions.columns:
        dec = decisions.with_columns(pl.col("notional").cast(pl.Float64))
    else:
        dec = decisions.with_columns(pl.lit(float(cfg.notional)).alias("notional"))
    keys = zip(dec["symbol"].to_list(), dec["day"].to_list(), dec["notional"].to_list(),
               strict=True)
    labels = label_pairs(((s, d, np.nan if n is None else n) for s, d, n in keys),
                         bars_by_symbol, fees, cfg)
    return dec.join(labels, on=["symbol", "day", "notional"], how="left",
                    maintain_order="left")
