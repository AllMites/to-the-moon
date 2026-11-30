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
  tax). net = (exit_gross - sell_fee) / (notional + buy_fee) - 1.
- Benchmark leg (frictionless index): compounded daily index returns from the close of the
  last trading day before entry to the last calendar day <= H.
- label = net - benchmark. label_risk = label / (std of daily excess returns over the
  window * sqrt(days in window)), an information-ratio style variant; null when the window
  has fewer than `min_obs` days or zero dispersion.
- Null (not extrapolated) when H is after the last day in the data, or when no bar after
  d exists to enter on.

The label describes holding the symbol from that decision's execution. It does not depend
on action or weight: for a buy a positive label is good, for a sell a positive label is the
excess return given up. Downstream code decides how to score each action.

Benchmark: `LabelConfig.benchmark` = "auto" (default) uses the PSEi series when its symbol
is present in the bars, else "EW"; "EW" forces an equal-weight, daily-rebalanced index of
every non-index name with a bar that day (delisted names count until they delist); any other
value is a symbol whose closes are the index. Free PSEi history is not available (see
docs/data-sources.md), so real-data runs fall back to EW.

DATA CAVEAT: real PSE prices start 2009-08-03 (PSE EDGE floor). A 10y label needs ten years
of data after entry, so on real data 10y labels exist only for decisions made through about
2015-2016 and are null afterwards. Nothing is extrapolated past the end of data; the null is
the honest answer. The fixture runs 2010-2020, so its 10y labels exist only for 2010 starts.
"""
from __future__ import annotations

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


def add_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # Feb 29
        return d.replace(year=d.year + years, day=28)


def resolve_benchmark(bars_by_symbol: dict[str, list[Bar]], cfg: LabelConfig) -> str:
    if cfg.benchmark.lower() == "auto":
        for s in cfg.index_symbols:
            if bars_by_symbol.get(s):
                return s
        return "EW"
    if cfg.benchmark.upper() == "EW":
        return "EW"
    if not bars_by_symbol.get(cfg.benchmark):
        raise KeyError(f"benchmark symbol {cfg.benchmark!r} has no bars")
    return cfg.benchmark


def _calendar(bars_by_symbol: dict[str, list[Bar]]) -> np.ndarray:
    days = {b.day.toordinal() for bars in bars_by_symbol.values() for b in bars}
    return np.array(sorted(days), dtype=np.int64)


def _closes_on(cal: np.ndarray, bars: list[Bar], cutoff: date | None = None) -> np.ndarray:
    """Closes on the calendar (NaN where no bar), dropping bars after `cutoff`."""
    out = np.full(len(cal), np.nan)
    for b in bars:
        if cutoff is not None and b.day > cutoff:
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
    return name, cal, mean


def _label_symbol(bars: list[Bar], days: np.ndarray, cal: np.ndarray, rb: np.ndarray,
                  fees: FeeModel, cfg: LabelConfig) -> dict[str, np.ndarray]:
    """Labels for one symbol at decision-day ordinals `days`."""
    bars = sorted(bars, key=lambda b: b.day)
    cut = _cutoff(bars)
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
    buy_fee = fees.total(cfg.notional, "buy")
    last_ord = cal[-1]
    for h, years in cfg.horizons.items():
        hz = np.array([add_years(date.fromordinal(int(x)), years).toordinal() for x in entry],
                      dtype=np.int64)
        ge = np.searchsorted(cal, hz, side="right") - 1
        stop = hz if cut is None else np.minimum(hz, cut.toordinal())
        k = np.maximum(np.searchsorted(sd, stop, side="right") - 1, jj)
        for i in np.flatnonzero(ok & (hz <= last_ord) & (gi >= 1)):
            a, b = gi[i], ge[i]
            exit_gross = cfg.notional * sc[k[i]] / so[jj[i]]
            net = (exit_gross - fees.total(float(exit_gross), "sell")) / (
                cfg.notional + buy_fee) - 1.0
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


def label_pairs(pairs: Iterable[tuple[str, date]], bars_by_symbol: dict[str, list[Bar]],
                fees: FeeModel, cfg: LabelConfig | None = None) -> pl.DataFrame:
    """Labels for unique (symbol, decision day) pairs.

    Columns: symbol, day, entry_day, benchmark, and per horizon h: ret_h (stock, after
    fees), bench_h, label_h (excess), label_risk_h. Labels are null, never extrapolated,
    when the horizon runs past the end of data.
    """
    cfg = cfg or LabelConfig()
    name, cal, rb = benchmark_returns(bars_by_symbol, cfg)
    by_sym: dict[str, list[date]] = {}
    for s, d in sorted(set(pairs)):
        by_sym.setdefault(s, []).append(d)
    frames = []
    for s, ds in by_sym.items():
        if s not in bars_by_symbol:
            raise KeyError(f"no bars for decision symbol {s!r}")
        ords = np.array([d.toordinal() for d in ds], dtype=np.int64)
        cols = _label_symbol(bars_by_symbol[s], ords, cal, rb, fees, cfg)
        entry = [date.fromordinal(int(x)) if x > 0 else None for x in cols.pop("entry_day")]
        df = pl.DataFrame({"symbol": [s] * len(ds), "day": ds, "entry_day": entry,
                           **cols}, schema_overrides={"entry_day": pl.Date})
        frames.append(df)
    schema = {"symbol": pl.Utf8, "day": pl.Date, "entry_day": pl.Date}
    for h in cfg.horizons:
        for col in ("ret", "bench", "label", "label_risk"):
            schema[f"{col}_{h}"] = pl.Float64
    out = pl.concat(frames) if frames else pl.DataFrame(schema=schema)
    out = out.with_columns(pl.col(pl.Float64).fill_nan(None))
    return out.with_columns(pl.lit(name).alias("benchmark"))


def label_decisions(decisions: pl.DataFrame, bars_by_symbol: dict[str, list[Bar]],
                    fees: FeeModel, cfg: LabelConfig | None = None) -> pl.DataFrame:
    """Left-join labels onto a decision frame with at least `symbol` and `day` columns."""
    pairs = zip(decisions["symbol"].to_list(), decisions["day"].to_list())
    labels = label_pairs(pairs, bars_by_symbol, fees, cfg)
    return decisions.join(labels, on=["symbol", "day"], how="left")
