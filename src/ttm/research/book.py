"""The portfolio book: approved strategies combined into one long-only paper book.

See docs/book.md. Timing (contracts.py): row t of every [T, N] array here uses panel rows
<= t only; a weight decided at the close of day t trades at the open of day t + 1.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from ttm.research import build, court, registry, signals, sim, stats
from ttm.research.contracts import VAULT_START, BuildSpec, Panel, Trial, VaultSealed, Verdict
from ttm.research.control import Control

VOL_WINDOW = 126           # trading days of a strategy's own net return used for its risk
N_TRUNCATION_ROWS = 3      # rows checked by register_book's look-ahead test


class BookError(ValueError):
    """The book cannot be built; the message names the offending trial id."""


# --- one strategy -----------------------------------------------------------------------

def _spec(trial: Trial, *, liquid: bool = False) -> BuildSpec:
    spec = BuildSpec(**trial.spec)
    if liquid:
        spec = replace(spec, min_med_value=max(spec.min_med_value, court.LIQUID_FLOOR))
    return spec


def _target(trial: Trial, panel: Panel, *, liquid: bool = False) -> np.ndarray:
    sig = signals.resolve(trial.family, trial.name, trial.params)
    return build.weights(np.asarray(sig.scores(panel), dtype=float), panel,
                         _spec(trial, liquid=liquid))


def strategy_target(trial: Trial, panel: Panel) -> np.ndarray:
    """[T, N] target weights of one trial, rebuilt from its signal and its BuildSpec."""
    return _target(trial, panel)


# --- combining ------------------------------------------------------------------------

def _trailing_vol(net: np.ndarray, start: int) -> np.ndarray:
    """[T] std (ddof 1) of net[t-125 .. t]; NaN until 126 rows exist from `start` on."""
    t_len = net.size
    x = np.where(np.arange(t_len) >= start, np.nan_to_num(net), 0.0)
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    w = VOL_WINDOW
    out = np.full(t_len, np.nan)
    rows = np.arange(max(start + w - 1, w - 1), t_len)
    if rows.size:
        s1 = c1[rows + 1] - c1[rows + 1 - w]
        s2 = c2[rows + 1] - c2[rows + 1 - w]
        out[rows] = np.sqrt(np.clip((s2 - s1 * s1 / w) / (w - 1), 0.0, None))
    return out


def _shares(targets: list[np.ndarray], trials: list[Trial], panel: Panel) -> np.ndarray:
    """[T, K] risk-budget share of each strategy. Row t uses net returns up to row t.

    Inverse trailing volatility once every strategy has VOL_WINDOW rows of its own simulated
    net return with a positive volatility; equal shares on every other row."""
    k = len(targets)
    t_len = len(panel.days)
    vols = np.column_stack([
        _trailing_vol(r.net, r.start)
        for r in (sim.run(panel, tg, _spec(tr)) for tg, tr in zip(targets, trials))])
    ok = np.all(np.isfinite(vols) & (vols > 0), axis=1)
    out = np.full((t_len, k), 1.0 / k)
    inv = 1.0 / vols[ok]
    out[ok] = inv / inv.sum(axis=1, keepdims=True)
    return out


def _caps(panel: Panel, control: Control) -> np.ndarray:
    p = control.portfolio
    cap = p.max_adv_frac * np.nan_to_num(panel.med_value, nan=0.0) / p.capital_php
    return np.minimum(cap, p.max_weight)


def _combine(trials: list[Trial], panel: Panel, control: Control, *, liquid: bool = False
             ) -> tuple[np.ndarray, np.ndarray]:
    t_n = panel.listed.shape
    if not trials:
        return np.zeros(t_n), np.zeros((t_n[0], 0))
    targets = [_target(tr, panel, liquid=liquid) for tr in trials]
    shares = _shares(targets, trials, panel)
    raw = sum(shares[:, [j]] * tg for j, tg in enumerate(targets))
    return np.minimum(raw, _caps(panel, control)), shares


def combine(trials: list[Trial], panel: Panel, control: Control) -> np.ndarray:
    """[T, N] book target: equal risk across strategies, summed per name, then capped at
    control.portfolio.max_weight and max_adv_frac * med_value / capital_php. What the caps
    cut stays in cash (row sum <= 1). No strategies: all zeros."""
    return _combine(trials, panel, control)[0]


# --- today's targets ------------------------------------------------------------------

@dataclass(frozen=True)
class BookState:
    strategies: list[str]
    weights: dict[str, float]          # symbol -> target weight at the panel's last close
    strategy_share: dict[str, float]   # trial id -> share of the risk budget that day


def load_trials(ids, root=None) -> list[Trial]:
    """The registry records of these ids. A missing id or a trial that did not pass is a
    BookError naming the id."""
    out = []
    for tid in ids:
        tr = registry.get(tid, root)
        if tr is None:
            raise BookError(f"book strategy {tid}: no such trial in the registry")
        if not tr.verdict.get("passed", False):
            raise BookError(f"book strategy {tid}: trial did not pass the court")
        out.append(tr)
    return out


def targets(panel: Panel, control: Control, root=None) -> BookState:
    trials = load_trials(control.book.strategies, root)
    w, shares = _combine(trials, panel, control)
    last = w[-1]
    return BookState(
        strategies=[t.trial_id for t in trials],
        weights={s: float(x) for s, x in zip(panel.symbols, last) if x > 0},
        strategy_share={t.trial_id: float(shares[-1, j]) for j, t in enumerate(trials)})


# --- orders ---------------------------------------------------------------------------

def _good(x) -> bool:
    return x is not None and math.isfinite(float(x)) and float(x) > 0


def to_orders(weights: dict[str, float], prev_shares: dict[str, float],
              close: dict[str, float], board_lot: dict[str, float], equity_php: float,
              min_order_value: float) -> tuple[dict[str, float], list[dict], list[str]]:
    """Target weights -> (shares after the orders, orders, skipped symbols).

    Target shares = floor(weight * equity / close / lot) * lot. An order is the difference
    to prev_shares. An order worth less than min_order_value is dropped (the position stays
    as it was) unless it sells the whole position. A symbol with no usable close or board
    lot is skipped: no order, its previous shares carried unchanged, its name in the third
    return value. Orders are {"symbol", "side", "shares", "est_value"}, sells first, each
    side in symbol order."""
    shares: dict[str, float] = {}
    sells, buys, skipped = [], [], []
    for sym in sorted(set(weights) | {s for s, q in prev_shares.items() if q}):
        prev = float(prev_shares.get(sym, 0.0))
        px, lot = close.get(sym), board_lot.get(sym)
        if not (_good(px) and _good(lot)):
            skipped.append(sym)
            if prev:
                shares[sym] = prev
            continue
        px, lot = float(px), float(lot)
        w = max(float(weights.get(sym, 0.0)), 0.0)
        tgt = math.floor(w * equity_php / px / lot + 1e-9) * lot
        diff = tgt - prev
        value = abs(diff) * px
        full_exit = tgt == 0 and prev > 0
        if diff == 0 or (value < min_order_value and not full_exit):
            new = prev
        else:
            new = tgt
            order = {"symbol": sym, "side": "buy" if diff > 0 else "sell",
                     "shares": abs(diff), "est_value": value}
            (buys if diff > 0 else sells).append(order)
        if new:
            shares[sym] = new
    return shares, sells + buys, skipped


# --- research views -------------------------------------------------------------------

def _book_spec(control: Control) -> BuildSpec:
    p = control.portfolio
    return BuildSpec(min_med_value=p.min_med_value, rebalance_every=p.rebalance_every,
                     max_weight=p.max_weight, capital=p.capital_php,
                     max_adv_frac=p.max_adv_frac)


def backtest(trials: list[Trial], panel: Panel, control: Control) -> sim.SimResult:
    """The combined target simulated net of costs."""
    return sim.run(panel, combine(trials, panel, control), _book_spec(control))


def capacity_curve(trials: list[Trial], panel: Panel, control: Control,
                   capitals=(100_000, 500_000, 5_000_000)) -> list[dict]:
    """At each capital: annualized net excess, Sharpe of daily excess and the average cash
    share of the book (rows from its first exposed day)."""
    out = []
    for cap in capitals:
        ctl = replace(control, portfolio=replace(control.portfolio, capital_php=float(cap)))
        res = backtest(trials, panel, ctl)
        s = res.start
        ex = res.excess[s:]
        cash = 1.0 - res.held[s:].sum(axis=1)
        out.append({"capital_php": float(cap), "ann_excess": stats.ann_mean(ex),
                    "sharpe": stats.sharpe(ex),
                    "cash_share": float(cash.mean()) if cash.size else 1.0})
    return out


def _lookahead_ok(trials, panel, control, full, seed) -> bool:
    live = np.flatnonzero(full.sum(axis=1) > 0)
    pool = live[live < len(panel.days) - 1]
    if pool.size == 0:
        return True
    pick = np.random.default_rng(seed).choice(pool, size=min(N_TRUNCATION_ROWS, pool.size),
                                              replace=False)
    return all(np.allclose(combine(trials, panel.upto(int(t)), control)[int(t)], full[int(t)],
                           rtol=1e-9, atol=1e-12) for t in sorted(pick))


def register_book(trials: list[Trial], panel: Panel, control: Control, root=None,
                  purpose: str = "research") -> Trial:
    """Judge the combined book like the court judges a strategy and append it to the
    registry as family "book" (it counts in the luck correction). Same verdict fields."""
    if not trials:
        raise BookError("register_book needs at least one strategy")
    if purpose not in ("research", "vault", "live"):
        raise ValueError(purpose)
    if purpose == "research" and panel.days[-1] >= VAULT_START:
        raise VaultSealed(f"panel ends {panel.days[-1]}, on or after {VAULT_START}")
    if purpose != "research" and panel.days[-1] < VAULT_START:
        raise ValueError(f"purpose {purpose!r} needs a panel reaching {VAULT_START}")

    ids = sorted(t.trial_id for t in trials)
    name = "book_" + hashlib.sha1("+".join(ids).encode()).hexdigest()[:12]
    params = {"strategies": ids, "vol_window": VOL_WINDOW}
    spec_d = asdict(control.portfolio)
    start, end = str(panel.days[0]), str(panel.days[-1])
    tid = registry.trial_id("book", name, params, spec_d, start, end)
    seed = int(hashlib.sha1(tid.encode()).hexdigest()[:8], 16)

    target = combine(trials, panel, control)
    lookahead_ok = _lookahead_ok(trials, panel, control, target, seed)
    res = sim.run(panel, target, _book_spec(control))
    m = court._metrics(res)
    liq = sim.run(panel, _combine(trials, panel, control, liquid=True)[0], _book_spec(control))
    liq_excess = stats.ann_mean(liq.excess[liq.start:])
    holds_liquid = bool(liq.start < len(panel.days) and liq_excess > 0)

    excess = np.full(len(panel.days), np.nan)
    excess[res.start:] = res.excess[res.start:]
    known = {t.trial_id: float(t.verdict["sharpe"]) for t in registry.all_trials(root, purpose)}
    known[tid] = m["sharpe"]
    srs = np.array(list(known.values()))
    var_sr = float(srs.var(ddof=1)) if srs.size > 1 else 0.0
    dsr = stats.deflated_sharpe(excess[res.start:], srs.size, var_sr)
    passed = bool(lookahead_ok and dsr >= court.DSR_LEVEL and holds_liquid
                  and m["subperiods_positive"] >= court.MIN_SUBPERIODS and m["ann_excess"] > 0)
    v = Verdict(n_days=m["n_days"], ann_ret=m["ann_ret"], ann_excess=m["ann_excess"],
                sharpe=m["sharpe"], max_drawdown=m["max_drawdown"], turnover=m["turnover"],
                deflated_sharpe_p=dsr, pbo=None, subperiods_positive=m["subperiods_positive"],
                holds_liquid=holds_liquid, lookahead_ok=lookahead_ok, passed=passed)
    lo, hi = stats.stationary_bootstrap_ci(excess[res.start:], seed=seed % 2**32)
    record = asdict(v) | {"extra": {
        "ann_excess_ci95": [lo, hi], "ann_excess_liquid": liq_excess,
        "ann_gross_excess": stats.ann_mean((res.gross - res.bench)[res.start:]),
        "n_trials_at_judgement": int(srs.size), "trial_sharpe_var": var_sr}}
    registry.register(family="book", name=name, params=params, spec=spec_d, start=start,
                      end=end, purpose=purpose, idea=None, verdict=record, excess=excess,
                      root=root)
    return registry.get(tid, root)
