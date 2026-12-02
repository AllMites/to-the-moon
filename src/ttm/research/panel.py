"""Build the research Panel from the point-in-time store. Holds the sealed-data lock.

purpose:
- "research" (default): end must be before VAULT_START, else VaultSealed. All search and
  court code uses this.
- "vault": allowed only when control/factory.toml has [vault] opened = true.
- "live": the daily ledger job only. Never writes research trials.
"""
from __future__ import annotations

import logging
import tomllib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ttm.data import store
from ttm.research.contracts import (
    BENCHMARK,
    LIQUIDITY,
    RESEARCH_START,
    TRUTH_DIR,
    VAULT_START,
    Panel,
    VaultSealed,
)

log = logging.getLogger("ttm.research")

CONTROL = Path(__file__).resolve().parents[3] / "control" / "factory.toml"
MED_WINDOW, MED_MIN = 126, 60
STALE_DAYS = 20            # no bar for this many trading days = not listed
DEFAULT_SPREAD = 0.02      # used until truth/liquidity.parquet exists
BENCH_FLOOR = 1_000_000    # fallback benchmark: equal weight of names above this


def vault_opened(control: Path = CONTROL) -> bool:
    try:
        return bool(tomllib.loads(control.read_text("utf-8")).get("vault", {}).get("opened"))
    except FileNotFoundError:
        return False


def _ffill(m: np.ndarray) -> np.ndarray:
    idx = np.where(np.isnan(m), 0, np.arange(m.shape[0])[:, None])
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(m, idx, axis=0)


def _pct(px: np.ndarray) -> np.ndarray:
    out = np.full_like(px, np.nan)
    out[1:] = px[1:] / px[:-1] - 1.0
    return out


def _wide(df: pl.DataFrame, col: str, di: np.ndarray, si: np.ndarray, shape) -> np.ndarray:
    m = np.full(shape, np.nan)
    m[di, si] = df[col].to_numpy()
    return m


def build_panel(start: date = RESEARCH_START, end: date | None = None, *,
                purpose: str = "research", root: Path | str | None = None,
                control: Path = CONTROL) -> Panel:
    if purpose not in ("research", "vault", "live"):
        raise ValueError(purpose)
    if end is None:
        end = VAULT_START - timedelta(days=1) if purpose == "research" else date.today()
    if purpose == "research" and end >= VAULT_START:
        raise VaultSealed(f"research data ends before {VAULT_START}; asked for {end}")
    if purpose == "vault" and not vault_opened(control):
        raise VaultSealed("vault is not opened in control/factory.toml")

    r = store._root(root)
    ok, _ = store.classify(store._latest(r, end, None))
    df = (ok.filter(pl.col("day").is_between(start, end)).sort(["seg_symbol", "day"])
            .with_columns(pl.col("value").rolling_median(MED_WINDOW, min_samples=MED_MIN)
                          .over("seg_symbol").alias("med_value")))
    days = sorted(df["day"].unique().to_list())
    symbols = sorted(df["seg_symbol"].unique().to_list())
    di = np.searchsorted(np.array(days), df["day"].to_numpy())
    si = np.searchsorted(np.array(symbols), df["seg_symbol"].to_numpy())
    shape = (len(days), len(symbols))
    t_idx = np.arange(shape[0])[:, None]

    open_ = _wide(df, "open", di, si, shape)
    close = _wide(df, "close", di, si, shape)
    value = _wide(df, "value", di, si, shape)
    med = _ffill(_wide(df, "med_value", di, si, shape))
    has = ~np.isnan(close)
    last_bar = np.maximum.accumulate(np.where(has, t_idx, -1), axis=0)
    listed = (last_bar >= 0) & (t_idx - last_bar <= STALE_DAYS)

    ret = _pct(_ffill(close))
    oret = _pct(_ffill(open_))

    spread = np.full(shape, DEFAULT_SPREAD)
    lot = np.ones(shape)
    liq = r / TRUTH_DIR / LIQUIDITY
    if liq.exists():
        ldf = pl.read_parquet(liq).filter(pl.col("day").is_between(start, end)
                                          & pl.col("symbol").is_in(symbols))
        ld = np.searchsorted(np.array(days), ldf["day"].to_numpy())
        ls = np.searchsorted(np.array(symbols), ldf["symbol"].to_numpy())
        keep = np.array([d in set(days) for d in ldf["day"].to_list()], dtype=bool)
        for name, target in (("spread", spread), ("board_lot", lot)):
            m = np.full(shape, np.nan)
            m[ld[keep], ls[keep]] = ldf[name].to_numpy()[keep]
            m = _ffill(m)
            np.copyto(target, m, where=~np.isnan(m))

    bench = r / TRUTH_DIR / BENCHMARK
    if bench.exists():
        b = dict(zip(*pl.read_parquet(bench).select("day", "ret").to_dict(as_series=False)
                     .values(), strict=True))
        bench_ret = np.array([b.get(d, np.nan) for d in days])
    else:
        log.warning("no truth/benchmark.parquet: benchmark is an equal-weight fallback")
        member = np.zeros(shape, dtype=bool)
        member[1:] = listed[:-1] & (np.nan_to_num(med[:-1]) >= BENCH_FLOOR)
        with np.errstate(invalid="ignore"):
            bench_ret = np.where(member.any(axis=1),
                                 np.nansum(np.where(member, ret, 0.0), axis=1)
                                 / np.maximum(member.sum(axis=1), 1), np.nan)

    macro: dict[str, np.ndarray] = {}
    for name, pts in store.load_macro(None, end, root=r).items():
        pts = sorted(pts, key=lambda p: (p.as_of, p.period))
        if not pts:
            continue
        pos = np.searchsorted(np.array([p.as_of for p in pts]), np.array(days), side="right") - 1
        vals = np.array([p.value for p in pts])
        macro[name] = np.where(pos >= 0, vals[np.maximum(pos, 0)], np.nan)

    return Panel(days=tuple(days), symbols=tuple(symbols), open=open_, close=close,
                 value=value, ret=ret, oret=oret, med_value=med, spread=spread,
                 board_lot=lot, listed=listed, bench_ret=bench_ret, macro=macro)
