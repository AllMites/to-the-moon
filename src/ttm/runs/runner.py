"""Run archetype x param grid x start dates through the engine and label every decision.

Output (one row per buy/sell decision; "hold" decisions are no-ops in the engine and are
not recorded): run_id, archetype, params_id, start, symbol, day, action, weight, notional
(PHP traded: portfolio value x |weight change| at the decision close; label fees scale with
it), executed (the engine filled it; False for orders it skipped, whose labels are null),
label_1y, label_10y, label_risk_1y, label_risk_10y, benchmark.

Labels come from `ttm.labels` (see its docstring for the definition). They are computed in
the parent process from the full price history, after all runs finish; the policies inside
the engine only ever see point-in-time history.

DATA CAVEAT: real prices start 2009-08 (PSE EDGE floor), so on real data label_10y is null
for decisions after about 2015-2016. Nulls are written as nulls, never extrapolated. The
fixture (2010-2020) only has 10y labels for decisions in 2010.

News archetype: its news_signal is `ttm.features.NewsToneSignal` over the `news` frame given
to `run_grid` (feature news_tone_7 at the decision day, scaled to [-1, 1]); null before news
coverage means no action, and only news published by the feature cutoff is visible. A grid
with news specs and no news frame raises instead of running a reactor that never acts.
Index symbols (PSEI) are benchmark-only and never traded.

Determinism: run order, params, and seeds depend only on the data and `seed`; multiprocessing
uses an ordered map, so two runs with the same inputs write identical tables.
"""
from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from ttm.archetypes import ARCHETYPES
from ttm.archetypes._common import current_weight, portfolio_value
from ttm.contracts import Bar, Decision, Policy
from ttm.data import store
from ttm.engine import FeeModel, load_fees
from ttm.engine import run as engine_run
from ttm.features import NewsToneSignal
from ttm.labels import (
    INDEX_SYMBOLS,
    LabelConfig,
    drop_invalid_bars,
    label_pairs,
    stopped_trading_warnings,
)
from ttm.labels.outcome import EW_NAME, resolve_benchmark

DEFAULT_ARCHETYPES = ("momentum", "disposition", "dca", "buyhold", "news")
DEFAULT_CASH = 1_000_000.0


@dataclass(frozen=True)
class RunSpec:
    run_id: int
    archetype: str
    params: Any
    params_id: str
    start: date


class Recorder:
    """Policy wrapper that records every non-hold decision the inner policy makes.

    `log` holds (decision, notional) where notional = portfolio value x |target weight -
    current weight| at the decision-day close: the PHP the decision asks the engine to trade.
    """

    def __init__(self, inner: Policy):
        self.inner = inner
        self.name = inner.name
        self.log: list[tuple[Decision, float]] = []

    def decide(self, today: date, history: dict[str, list[Bar]], cash: float,
               holdings: dict[str, float]) -> list[Decision]:
        out = self.inner.decide(today, history, cash, holdings) or []
        acted = [d for d in out if d.action != "hold"]
        if acted:
            pv = portfolio_value(cash, holdings, history)
            for d in acted:
                cur = current_weight(d.symbol, cash, holdings, history)
                self.log.append((d, pv * abs(float(d.weight) - cur)))
        return out


def params_id(params: Any) -> str:
    """Stable readable id: field=value pairs in declaration order."""
    return ";".join(f"{f.name}={getattr(params, f.name)}" for f in dataclasses.fields(params))


def quarter_starts(days: list[date], last_start: date, every_months: int = 3) -> list[date]:
    """First trading day on or after each period start, up to `last_start`."""
    if not days:
        return []
    out, y, m = [], days[0].year, days[0].month
    i = 0
    while True:
        target = date(y, m, 1)
        if target > last_start:
            break
        while i < len(days) and days[i] < target:
            i += 1
        if i == len(days) or days[i] > last_start:
            break
        if not out or days[i] != out[-1]:
            out.append(days[i])
        m += every_months
        y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return out


def build_specs(starts: list[date], archetypes: tuple[str, ...] = DEFAULT_ARCHETYPES,
                seed: int = 0) -> list[RunSpec]:
    """Archetype x params grid x start date. `seed` shifts every params seed."""
    specs: list[RunSpec] = []
    for name in archetypes:
        pcls, _ = ARCHETYPES[name]
        for p in pcls.grid():
            p = dataclasses.replace(p, seed=p.seed + 1000 * seed)
            pid = params_id(p)
            for s in starts:
                specs.append(RunSpec(len(specs), name, p, pid, s))
    return specs


# ---- worker side -------------------------------------------------------------------------

_W: dict[str, Any] = {}


def load_raw(root: Path | str) -> dict[str, list[Bar]]:
    return {s: b for s, b in store.load_bars(None, date(1900, 1, 1), date(2100, 1, 1),
                                             root=root).items() if b}


def load_all(root: Path | str) -> dict[str, list[Bar]]:
    """Every symbol's bars, without invalid (non-positive price) rows; see
    `ttm.labels.drop_invalid_bars`, whose warnings `python -m ttm.runs` writes."""
    return {s: b for s, b in drop_invalid_bars(load_raw(root))[0].items() if b}


def _init(bars: dict[str, list[Bar]] | None, root: str | None, fees: FeeModel, cash: float,
          end: date, index_symbols: tuple[str, ...], news: pl.DataFrame | None = None) -> None:
    if bars is None:
        bars = load_all(root)
    _W["bars"] = {s: b for s, b in bars.items() if s not in index_symbols}
    _W["fees"], _W["cash"], _W["end"] = fees, cash, end
    # One signal per worker: it is pure (fixed frame, per-day cache), so runs can share it.
    _W["news_signal"] = None if news is None else NewsToneSignal(news)


def run_one(spec: RunSpec) -> list[tuple]:
    _, pol_cls = ARCHETYPES[spec.archetype]
    if spec.archetype == "news":
        if _W.get("news_signal") is None:
            raise ValueError("news archetype needs a news frame (run_grid news=...)")
        policy = pol_cls(_W["news_signal"], spec.params)
    else:
        policy = pol_cls(spec.params)
    rec = Recorder(policy)
    res = engine_run(rec, _W["bars"], spec.start, _W["end"], _W["cash"], _W["fees"])
    flags = executed_flags(rec.log, res)
    return [(spec.run_id, d.symbol, d.day, d.action, float(d.weight), n, ok)
            for (d, n), ok in zip(rec.log, flags, strict=True)]


def executed_flags(log: list[tuple[Decision, float]], res: Any) -> list[bool]:
    """True per logged decision when the engine filled it (a policy trade on the next fill day).

    A decision fills at the next open of its symbol; it is pending until then and a newer
    decision on the same symbol replaces it. So decision i can only be filled on a day in
    (its day, the symbol's next decision day]. Orders in `res.skipped` (below the minimum
    order value, fees above proceeds) never produce a trade and so are False, as are orders
    that were replaced or that the delisting liquidation pre-empted.
    """
    fills: dict[tuple[str, str], list[date]] = {}
    for t in res.trades:
        if t.reason == "policy":
            fills.setdefault((t.symbol, t.side), []).append(t.day)
    nxt: dict[int, date | None] = {}
    last: dict[str, date] = {}
    for i in range(len(log) - 1, -1, -1):
        d = log[i][0]
        nxt[i] = last.get(d.symbol)
        last[d.symbol] = d.day
    out = []
    for i, (d, _) in enumerate(log):
        hi = nxt[i]
        out.append(any(d.day < f and (hi is None or f <= hi)
                       for f in fills.get((d.symbol, d.action), ())))
    return out


def executed_share(table: pl.DataFrame) -> float:
    """Share of recorded decisions the engine actually executed (NaN for an empty table)."""
    if table.height == 0:
        return float("nan")
    return float(table["executed"].sum()) / table.height


# ---- driver ------------------------------------------------------------------------------

def run_grid(bars: dict[str, list[Bar]], specs: list[RunSpec], fees: FeeModel,
             cash: float = DEFAULT_CASH, workers: int | None = None,
             root: Path | str | None = None, label_cfg: LabelConfig | None = None,
             news: pl.DataFrame | None = None) -> pl.DataFrame:
    """Run every spec and return the labeled decision table.

    With workers > 1 and `root` given, each worker loads bars from `root` itself (cheaper
    than pickling them); otherwise bars are sent to workers. `news` (ttm.news.SCHEMA) feeds
    the news archetype and is required when any spec is a news run.
    """
    if news is None and any(s.archetype == "news" for s in specs):
        raise ValueError("news archetype specs need a news frame; pass news= or drop 'news'")
    cfg = label_cfg or LabelConfig()
    end = max(b.day for v in bars.values() for b in v)
    init_args = (None if (root is not None) else bars, str(root) if root else None,
                 fees, cash, end, cfg.index_symbols, news)
    workers = workers or os.cpu_count() or 1
    rows: list[tuple] = []
    if workers <= 1 or len(specs) <= 1:
        _init(bars, None, fees, cash, end, cfg.index_symbols, news)
        for s in specs:
            rows.extend(run_one(s))
    else:
        chunk = max(1, len(specs) // (workers * 8))
        with mp.get_context("spawn").Pool(workers, _init, init_args) as pool:
            for part in pool.imap(run_one, specs, chunksize=chunk):
                rows.extend(part)
    dec = pl.DataFrame(rows, schema={"run_id": pl.Int64, "symbol": pl.Utf8, "day": pl.Date,
                                     "action": pl.Utf8, "weight": pl.Float64,
                                     "notional": pl.Float64, "executed": pl.Boolean}, orient="row")
    meta = pl.DataFrame({"run_id": [s.run_id for s in specs],
                         "archetype": [s.archetype for s in specs],
                         "params_id": [s.params_id for s in specs],
                         "start": [s.start for s in specs]},
                        schema={"run_id": pl.Int64, "archetype": pl.Utf8,
                                "params_id": pl.Utf8, "start": pl.Date})
    dec = dec.join(meta, on="run_id", how="left", maintain_order="left")
    cols = ["run_id", "archetype", "params_id", "start", "symbol", "day", "action", "weight",
            "notional", "executed"]
    lab = [f"label_{h}" for h in cfg.horizons] + [f"label_risk_{h}" for h in cfg.horizons]
    # Label executed rows only: skipped ones get null labels anyway, and on real data a DCA
    # run records ~10^5 skipped sub-minimum orders. Labels depend only on the key.
    keys = ["symbol", "day", "notional"]
    ex = dec.filter(pl.col("executed")).select(keys).unique(keys, maintain_order=True)
    labels = label_pairs(ex.iter_rows(), bars, fees, cfg).select(keys + lab)
    name = resolve_benchmark(bars, cfg)
    labeled = dec.join(labels, on=keys, how="left", maintain_order="left").with_columns(
        pl.lit(EW_NAME if name == "EW" else name).alias("benchmark"))
    # Skipped decisions stay for audit but are not decisions to learn from: null labels.
    labeled = labeled.with_columns([pl.when(pl.col("executed")).then(pl.col(c)).alias(c)
                                    for c in lab])
    return labeled.select(cols + lab + ["benchmark"])


def run_warnings(bars: dict[str, list[Bar]], label_cfg: LabelConfig | None = None
                 ) -> pl.DataFrame:
    """Run-log warnings for the data behind a run table (see `stopped_trading_warnings`).

    Names that stop trading without `delisted_on` exit at their last close in the labels;
    each gets a row here. `python -m ttm.runs` writes it beside the table.
    """
    return stopped_trading_warnings(bars, label_cfg)


def default_specs(bars: dict[str, list[Bar]], archetypes: tuple[str, ...] = DEFAULT_ARCHETYPES,
                  seed: int = 0, every_months: int = 3,
                  index_symbols: tuple[str, ...] = INDEX_SYMBOLS) -> list[RunSpec]:
    """Start dates every `every_months` months, the last at least one year before data end."""
    days = sorted({b.day for s, v in bars.items() if s not in index_symbols for b in v})
    if not days:
        return []
    end = days[-1]
    last_start = end.replace(year=end.year - 1) if not (end.month == 2 and end.day == 29) \
        else end.replace(year=end.year - 1, day=28)
    return build_specs(quarter_starts(days, last_start, every_months), archetypes, seed)


__all__ = [
    "DEFAULT_ARCHETYPES",
    "Recorder",
    "RunSpec",
    "build_specs",
    "default_specs",
    "executed_flags",
    "executed_share",
    "load_all",
    "load_fees",
    "load_raw",
    "params_id",
    "quarter_starts",
    "run_grid",
    "run_one",
    "run_warnings",
]
