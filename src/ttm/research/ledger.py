"""The daily PAPER ledger (docs/ledger.md). No real order is placed by anything, ever.

    uv run python -m ttm.research.ledger [--day YYYY-MM-DD] [--dry-run] [--ledger-dir ledger]

One file `ledger/<day>.json` per trading day, hash-chained (rule in ttm.portal.build).
`positions` are the shares held at that day's close; `orders` are tomorrow's paper orders,
decided at this close and assumed filled at the next day's open. Equity and bench_equity
are normalized to 1.0 on the first entry.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from ttm.data import store
from ttm.engine.fees import load_fees
from ttm.portal.build import GENESIS, TRAILING_DAYS, entry_hash, verify_chain
from ttm.research import book as book_mod
from ttm.research import control as control_mod
from ttm.research.contracts import RESEARCH_START
from ttm.research.panel import build_panel
from ttm.truth import actions as actions_mod
from ttm.truth.costs import cost_frac

LEDGER_DIR = Path("ledger")
NO_STRATEGIES = ("no strategies approved: holding cash; "
                 "the comparison is against the index fund")


class LedgerError(RuntimeError):
    """The ledger cannot be written or its chain is broken."""


# ---- files and chain -----------------------------------------------------------------

def read_entries(ledger_dir: Path | str) -> list[dict]:
    d = Path(ledger_dir)
    if not d.is_dir():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]


def verify(ledger_dir: Path | str) -> int:
    """Re-hash the whole chain. Raises LedgerError on any break; returns the entry count."""
    d = Path(ledger_dir)
    files = sorted(d.glob("*.json")) if d.is_dir() else []
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    for p, e in zip(files, entries, strict=True):
        if p.stem != e.get("day"):
            raise LedgerError(f"{p.name}: file name does not match its day {e.get('day')!r}")
    rep = verify_chain(entries)
    if not rep.ok:
        raise LedgerError(f"ledger chain broken at {rep.broken_at}: {rep.reason}")
    return rep.n


def _seal(entry: dict, prev_hash: str) -> dict:
    entry["prev_hash"] = prev_hash
    entry.pop("hash", None)
    entry["hash"] = entry_hash(entry)
    return entry


def _write(ledger_dir: Path, entry: dict) -> None:
    ledger_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(entry, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (ledger_dir / f"{entry['day']}.json").write_text(text, encoding="utf-8")


def _qty(x: float) -> float | int:
    x = round(float(x), 6)
    return int(x) if x == int(x) else x


# ---- mark to market ------------------------------------------------------------------

def _last_px(panel, t: int, j: int, sym: str) -> float:
    col = panel.close[: t + 1, j]
    ok = np.flatnonzero(~np.isnan(col))
    if not ok.size:
        raise LedgerError(f"no close known for held symbol {sym} by {panel.days[t]}")
    return float(col[ok[-1]])


def _seg(sym: str) -> int:
    return int(sym.split(store.SEGMENT_SEP, 1)[1]) if store.SEGMENT_SEP in sym else 1


def _apply_actions(shares: dict, cash: float, orders: list[dict], acts: pl.DataFrame | None,
                   d0: date, d1: date) -> tuple[float, set[str]]:
    """Splits and stock dividends scale shares (and pending orders); cash dividends add
    cash. Actions with ex-date in (d0, d1], public by d1. Returns (cash, scaled symbols)."""
    scaled: set[str] = set()
    if acts is None or not acts.height or not shares:
        return cash, scaled
    rows = (acts.filter(pl.col("ex_date").is_not_null() & (pl.col("ex_date") > d0)
                        & (pl.col("ex_date") <= d1) & (pl.col("as_of") <= d1)
                        & pl.col("kind").is_in(["split", "stock_div", "cash_div"]))
                .with_columns((pl.col("kind") != "cash_div").alias("_late"))
                .sort(["ex_date", "_late"]))
    for r in rows.iter_rows(named=True):
        for h in [s for s in shares if store.base_symbol(s) == r["symbol"]]:
            if r["kind"] == "cash_div":
                cash += shares[h] * float(r["cash"] or 0.0)
                continue
            m = float(r["ratio"]) if r["kind"] == "split" else 1.0 + float(r["ratio"])
            shares[h] *= m
            scaled.add(h)
            for o in orders:
                if o["symbol"] == h:
                    o["shares"] = o["shares"] * m
    return cash, scaled


def _rekey(shares: dict, scaled: set[str], panel, t0: int, t: int, col: dict,
           notes: list[str]) -> None:
    """A price break cuts a name into segments (SYM, SYM#2). Move a holding whose segment
    has no bar after t0 onto the next segment that does. Without a recorded action the
    share count is scaled so the holding keeps its value."""
    for h in list(shares):
        j = col.get(h)
        if j is None:
            continue
        if (~np.isnan(panel.close[t0 + 1: t + 1, j])).any():
            continue
        base = store.base_symbol(h)
        later = sorted((s for s in panel.symbols
                        if store.base_symbol(s) == base and _seg(s) > _seg(h)
                        and (~np.isnan(panel.close[t0 + 1: t + 1, col[s]])).any()), key=_seg)
        if not later:
            continue
        new, jn = later[0], col[later[0]]
        if h not in scaled:
            shares[new] = shares.pop(h) * _last_px(panel, t0, j, h) / _last_px(panel, t, jn, new)
            notes.append(f"{h} continued as {new} with no recorded action: "
                         "shares scaled to keep value")
        else:
            shares[new] = shares.pop(h)
            notes.append(f"{h} continued as {new}")


def _fill(shares: dict, cash: float, orders: list[dict], panel, t: int, col: dict,
          notes: list[str]) -> float:
    """Paper fills: yesterday's orders at today's open, cost from ttm.truth.costs."""
    fees = load_fees()
    missed = 0
    for o in orders:
        sym, j = o["symbol"], col.get(o["symbol"])
        px = float(panel.open[t, j]) if j is not None else math.nan
        if not (math.isfinite(px) and px > 0):
            missed += 1
            continue
        c = float(cost_frac(o["side"], panel.spread[t, j], fees))
        if o["side"] == "sell":
            q = min(float(o["shares"]), shares.get(sym, 0.0))
            cash += q * px * (1 - c)
            left = shares.get(sym, 0.0) - q
            if left > 1e-9:
                shares[sym] = left
            else:
                shares.pop(sym, None)
        else:
            lot = float(panel.board_lot[t, j]) or 1.0
            q = min(float(o["shares"]), math.floor(max(cash, 0.0) / (px * (1 + c)) / lot) * lot)
            if q <= 0:
                missed += 1
                continue
            cash -= q * px * (1 + c)
            shares[sym] = shares.get(sym, 0.0) + q
    if missed:
        notes.append(f"{missed} order(s) not filled (no open price or no cash)")
    return cash


# ---- one entry -----------------------------------------------------------------------

def _entry(day: date, panel, t: int, ctl, entries: list[dict], acts, root
           ) -> tuple[dict, bool]:
    """Build the unsealed entry for `day` (panel row t). Returns (entry, trip_kill)."""
    cap = float(ctl.portfolio.capital_php)
    col = {s: i for i, s in enumerate(panel.symbols)}
    notes: list[str] = []
    anchor = next((e for e in reversed(entries) if e["status"] != "gap"), None)
    if anchor is None:
        shares: dict[str, float] = {}
        cash, bench = cap, 1.0
    else:
        t0 = panel.days.index(date.fromisoformat(anchor["day"]))
        shares = {p["symbol"]: float(p["shares"]) for p in anchor["positions"]}
        for s in shares:
            if s not in col:
                raise LedgerError(f"held symbol {s} is not in the panel")
        cash = cap * anchor["equity"] - sum(
            q * _last_px(panel, t0, col[s], s) for s, q in shares.items())
        orders = [dict(o) for o in anchor["orders"]] if entries[-1] is anchor else []
        cash, scaled = _apply_actions(shares, cash, orders, acts, panel.days[t0], day)
        _rekey(shares, scaled, panel, t0, t, col, notes)
        cash = _fill(shares, cash, orders, panel, t, col, notes)
        br = np.nan_to_num(panel.bench_ret[t0 + 1: t + 1], nan=0.0)
        bench = float(anchor["bench_equity"] * np.prod(1.0 + br))
    px = {s: _last_px(panel, t, col[s], s) for s in shares}
    value = {s: q * px[s] for s, q in shares.items()}
    eq_php = cash + sum(value.values())
    eq = eq_php / cap if anchor is not None else 1.0
    strategies = list(ctl.book.strategies)
    status, trip = "ok", False

    def sell_all() -> list[dict]:
        return [{"symbol": s, "side": "sell", "shares": _qty(q), "est_value": round(value[s], 2)}
                for s, q in sorted(shares.items())]

    orders_out: list[dict] = []
    if ctl.safety.kill:
        status, orders_out = "killed", sell_all()
        notes.append("kill flag set: exit to index fund")
    elif ctl.run.paused:
        status = "paused"
        notes.append("paused: positions carried, no orders")
    else:
        breach = ""
        if strategies:
            hist = [e["equity"] for e in entries] + [eq]
            dd = 1.0 - eq / max(hist)
            if dd >= ctl.safety.max_drawdown:
                breach = f"drawdown {dd:.1%} reached the {ctl.safety.max_drawdown:.0%} limit"
            bh = [e["bench_equity"] for e in entries] + [bench]
            if not breach and len(hist) > TRAILING_DAYS:
                i = len(hist) - 1 - TRAILING_DAYS
                gap = (bh[-1] / bh[i] - 1.0) - (hist[-1] / hist[i] - 1.0)
                if gap >= ctl.safety.max_gap_vs_benchmark:
                    breach = (f"trailing {TRAILING_DAYS}-day shortfall vs index fund {gap:.1%} "
                              f"reached the {ctl.safety.max_gap_vs_benchmark:.0%} limit")
        if breach:
            status, trip, orders_out = "killed", True, sell_all()
            notes.append(f"safety limit: {breach}; kill set in control/factory.toml; "
                         "exit to index fund")
        else:
            weights: dict[str, float] = {}
            if strategies:
                weights = book_mod.targets(panel, ctl, root).weights
            else:
                notes.append(NO_STRATEGIES)
            need = set(weights) | set(shares)
            close = {s: float(panel.close[t, col[s]]) for s in need
                     if s in col and not np.isnan(panel.close[t, col[s]])}
            lots = {s: float(panel.board_lot[t, col[s]]) for s in close}
            _, orders_out, skipped = book_mod.to_orders(
                weights, shares, close, lots, cap * eq, load_fees().min_order_value)
            orders_out = [{**o, "shares": _qty(o["shares"]), "est_value": round(o["est_value"], 2)}
                          for o in orders_out]
            if skipped:
                notes.append("skipped (no price or lot): " + ", ".join(sorted(skipped)))
    positions = [{"symbol": s, "weight": round(value[s] / eq_php, 8), "shares": _qty(q)}
                 for s, q in sorted(shares.items())]
    return ({"day": day.isoformat(), "status": status, "prev_hash": "", "hash": "",
             "book": strategies, "equity": round(eq, 10), "bench_equity": round(bench, 10),
             "positions": positions, "orders": orders_out, "note": "; ".join(notes)}, trip)


def _gap_entry(day: date, last: dict) -> dict:
    return {"day": day.isoformat(), "status": "gap", "prev_hash": "", "hash": "",
            "book": last["book"], "equity": last["equity"], "bench_equity": last["bench_equity"],
            "positions": last["positions"], "orders": [], "note": "missed run"}


def run(day: date | None = None, ledger_dir: Path | str = LEDGER_DIR, *,
        dry_run: bool = False, root: Path | str | None = None,
        control_path: Path | str | None = None) -> list[dict]:
    """Write the entry for `day` (default: last trading day in the store), preceded by one
    gap entry per missed trading day. Returns the entries written (none if already done)."""
    ledger_dir = Path(ledger_dir)
    ctl_path = Path(control_path) if control_path else control_mod.DEFAULT_PATH
    ctl = control_mod.load(ctl_path)
    entries = read_entries(ledger_dir)
    if entries:
        verify(ledger_dir)
    panel = build_panel(RESEARCH_START, day, purpose="live", root=root)
    if not panel.days:
        raise LedgerError("the store has no trading days")
    day = day or panel.days[-1]
    if day not in panel.days:
        raise LedgerError(f"{day} is not a trading day in the store")
    t = panel.days.index(day)
    if entries and entries[-1]["day"] >= day.isoformat():
        print(f"ledger already has {entries[-1]['day']}: nothing to do")
        return []
    acts = actions_mod.load(root)
    out: list[dict] = []
    if entries:
        for d in panel.days[:t]:
            if d.isoformat() > entries[-1]["day"]:
                g = _seal(_gap_entry(d, entries[-1]), entries[-1]["hash"])
                entries.append(g)
                out.append(g)
                if not dry_run:
                    _write(ledger_dir, g)
    entry, trip = _entry(day, panel, t, ctl, entries, acts, root)
    _seal(entry, entries[-1]["hash"] if entries else GENESIS)
    out.append(entry)
    if not dry_run:
        _write(ledger_dir, entry)
        verify(ledger_dir)
        if trip:
            control_mod.set_value(ctl_path, "safety", "kill", True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ttm.research.ledger", description=__doc__)
    ap.add_argument("--day", type=date.fromisoformat, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print, write nothing")
    ap.add_argument("--ledger-dir", default=str(LEDGER_DIR))
    ap.add_argument("--root", default=None, help="data root (default: data/)")
    ap.add_argument("--control", default=None)
    a = ap.parse_args(argv)
    try:
        out = run(a.day, a.ledger_dir, dry_run=a.dry_run, root=a.root, control_path=a.control)
    except LedgerError as e:
        sys.exit(f"LEDGER ERROR: {e}")
    for e in out:
        if a.dry_run:
            print(json.dumps(e, indent=2, sort_keys=True, ensure_ascii=False))
        print(f"{e['day']} {e['status']} equity {e['equity']:.4f} "
              f"bench {e['bench_equity']:.4f} orders {len(e['orders'])}"
              + ("  (dry run)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
