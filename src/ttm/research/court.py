"""The court: the one function every strategy idea must pass. See docs/court.md.

judge() refuses sealed data, runs the truncation (look-ahead) test, builds the book,
simulates it net of costs, scores it, registers the trial (pass or fail: failed trials are
the denominator of the luck correction) and returns a Verdict.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, replace

import numpy as np

from ttm.research import build, registry, sim, stats
from ttm.research.contracts import VAULT_START, BuildSpec, Panel, Signal, VaultSealed, Verdict

DEFAULT_SPEC = BuildSpec()
N_TRUNCATION_ROWS = 5
LIQUID_FLOOR = 5_000_000.0
DSR_LEVEL = 0.95
MIN_SUBPERIODS = 3


def _readonly(panel: Panel) -> Panel:
    """Same panel with read-only array views, so a signal cannot write into the data."""
    def ro(a):
        if not isinstance(a, np.ndarray):
            return a
        v = a.view()
        v.flags.writeable = False
        return v
    kw = {k: ro(v) for k, v in vars(panel).items()}
    kw["macro"] = {k: ro(v) for k, v in panel.macro.items()}
    kw["extra"] = {k: ro(v) for k, v in panel.extra.items()}
    return Panel(**kw)


def truncation_ok(signal: Signal, panel: Panel, full: np.ndarray, seed: int,
                  rows: np.ndarray | None = None) -> bool:
    """scores(panel.upto(t))[t] == scores(panel)[t] at N seeded random rows, NaN-equal.

    Rows are drawn from `rows` (the court passes the rebalance rows, the only rows whose
    scores reach a trade) or else from the whole panel past its first tenth.
    """
    t_len = len(panel.days)
    pool = np.asarray(rows if rows is not None else [], dtype=int)
    pool = pool[pool < t_len - 1]
    if pool.size == 0:
        pool = np.arange(min(max(t_len // 10, 1), t_len - 1), t_len)
    pick = np.random.default_rng(seed).choice(pool, size=min(N_TRUNCATION_ROWS, pool.size),
                                              replace=False)
    for t in sorted(int(x) for x in pick):
        part = np.asarray(signal.scores(panel.upto(t)), dtype=float)
        if part.shape != (t + 1, full.shape[1]):
            return False
        if not np.allclose(part[t], full[t], rtol=1e-9, atol=1e-12, equal_nan=True):
            return False
    return True


def _metrics(res: sim.SimResult) -> dict:
    s = res.start
    net, ex = res.net[s:], res.excess[s:]
    return {"n_days": int(net.size), "ann_ret": stats.ann_return(net),
            "ann_excess": stats.ann_mean(ex), "sharpe": stats.sharpe(ex),
            "max_drawdown": stats.max_drawdown(net), "turnover": float(res.turnover),
            "subperiods_positive": stats.subperiods_positive(ex)}


def judge(signal: Signal, panel: Panel, spec: BuildSpec = DEFAULT_SPEC, *,
          idea: str | None = None, root=None, register: bool = True,
          purpose: str = "research") -> Verdict:
    if purpose not in ("research", "vault", "live"):
        raise ValueError(purpose)
    if purpose == "research" and panel.days[-1] >= VAULT_START:
        raise VaultSealed(f"panel ends {panel.days[-1]}, on or after {VAULT_START}")
    if purpose != "research" and panel.days[-1] < VAULT_START:
        # A vault or live run on research data would be judged outside the research
        # count, so a search could dodge the deflation by labelling its trials "vault".
        raise ValueError(f"purpose {purpose!r} needs a panel reaching {VAULT_START}; "
                         f"this one ends {panel.days[-1]}")

    params = dict(signal.params())
    spec_d = asdict(spec)
    start, end = str(panel.days[0]), str(panel.days[-1])
    tid = registry.trial_id(signal.family, signal.name, params, spec_d, start, end)
    seed = int(hashlib.sha1(tid.encode()).hexdigest()[:8], 16)

    view = _readonly(panel)
    scores = np.array(signal.scores(view), dtype=float)
    if scores.shape != panel.listed.shape:
        raise ValueError(f"{signal.name}: scores shape {scores.shape} != {panel.listed.shape}")
    lookahead_ok = truncation_ok(signal, view, scores, seed,
                                 build.rebalance_rows(scores, panel, spec))

    res = sim.run(panel, build.weights(scores, panel, spec), spec)
    m = _metrics(res)
    liq_spec = replace(spec, min_med_value=max(spec.min_med_value, LIQUID_FLOOR))
    liq = sim.run(panel, build.weights(scores, panel, liq_spec), liq_spec)
    liq_excess = stats.ann_mean(liq.excess[liq.start:])
    holds_liquid = bool(liq.start < len(panel.days) and liq_excess > 0)

    excess = np.full(len(panel.days), np.nan)
    excess[res.start:] = res.excess[res.start:]

    prior = registry.all_trials(root, "research")
    known = {t.trial_id: float(t.verdict["sharpe"]) for t in prior}
    known[tid] = m["sharpe"]           # this trial counts once, fresh or re-run
    srs = np.array(list(known.values()))
    var_sr = float(srs.var(ddof=1)) if srs.size > 1 else 0.0
    dsr = stats.deflated_sharpe(excess[res.start:], srs.size, var_sr)

    passed = bool(lookahead_ok and dsr >= DSR_LEVEL and m["subperiods_positive"] >= MIN_SUBPERIODS
                  and holds_liquid and m["ann_excess"] > 0)
    v = Verdict(n_days=m["n_days"], ann_ret=m["ann_ret"], ann_excess=m["ann_excess"],
                sharpe=m["sharpe"], max_drawdown=m["max_drawdown"], turnover=m["turnover"],
                deflated_sharpe_p=dsr, pbo=None, subperiods_positive=m["subperiods_positive"],
                holds_liquid=holds_liquid, lookahead_ok=lookahead_ok, passed=passed)

    if register:
        lo, hi = stats.stationary_bootstrap_ci(excess[res.start:], seed=seed % 2**32)
        record = asdict(v) | {"extra": {
            "ann_excess_ci95": [lo, hi], "ann_excess_liquid": liq_excess,
            "ann_gross_excess": stats.ann_mean((res.gross - res.bench)[res.start:]),
            "n_trials_at_judgement": int(srs.size), "trial_sharpe_var": var_sr}}
        registry.register(family=signal.family, name=signal.name, params=params, spec=spec_d,
                          start=start, end=end, purpose=purpose, idea=idea, verdict=record,
                          excess=excess, root=root)
    return v


def search_pbo(trial_ids: list[str], root=None) -> float:
    """PBO of one search: CSCV over the registered daily excess of these trials."""
    return stats.pbo(registry.returns_matrix(trial_ids, root))
