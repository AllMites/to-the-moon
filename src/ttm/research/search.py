"""The search runner: one fixed list of trials, decided before any result is seen.

plan() is the whole search. run() judges it in order through the court, registering every
trial (purpose "research"). A signal that raises is recorded in
<data root>/trials/_errors.jsonl and the search goes on; nothing is dropped silently.
"""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import combinations

from ttm.research import court, registry, signals
from ttm.research.contracts import BuildSpec, Panel, Signal

REBALANCE = (21, 63)
# Timing families trade on the calendar; one cadence each, chosen to fit the rule.
TIMING_REBALANCE = {"turn_of_month": (1,), "sell_in_may": (21,)}
COMBO_REBALANCE = 21
# Search 2 (decision 40): fewer trades. Every non-timing single variant, slower cadences.
SLOW_REBALANCE = (126, 252)
ERRORS = "_errors.jsonl"


def plan(search: int = 1) -> list[tuple[Signal, BuildSpec]]:
    """Every (signal, spec) a search judges, in order. Search 1: single variants, then combos.
    Search 2: non-timing single variants at SLOW_REBALANCE."""
    out: list[tuple[Signal, BuildSpec]] = []
    if search == 2:
        for s in signals.all_signals().values():
            if s.family not in TIMING_REBALANCE:
                out.extend((s, BuildSpec(rebalance_every=k)) for k in SLOW_REBALANCE)
        return out
    if search != 1:
        raise ValueError(f"unknown search {search}")
    for s in signals.all_signals().values():
        for k in TIMING_REBALANCE.get(s.family, REBALANCE):
            out.append((s, BuildSpec(rebalance_every=k)))
    canon = [s for fam, s in signals.canonical().items() if fam not in TIMING_REBALANCE]
    for a, b in combinations(canon, 2):
        out.append((signals.Combo((a, b)), BuildSpec(rebalance_every=COMBO_REBALANCE)))
    return out


def trial_key(signal: Signal, spec: BuildSpec, start: str = "", end: str = "") -> str:
    """The registry id this item gets on a panel from start to end."""
    return registry.trial_id(signal.family, signal.name, dict(signal.params()), asdict(spec),
                             str(start), str(end))


def _record_error(root, signal: Signal, spec: BuildSpec, tid: str, exc: BaseException) -> None:
    d = registry.trials_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    line = {"trial_id": tid, "family": signal.family, "name": signal.name,
            "rebalance_every": spec.rebalance_every, "error": repr(exc),
            "traceback": traceback.format_exc(limit=5),
            "at": datetime.now(UTC).isoformat(timespec="seconds")}
    with open(d / ERRORS, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, default=str) + "\n")


def run(panel: Panel | None = None, root=None, limit: int | None = None,
        search: int = 1) -> list[str]:
    """Judge the plan (first `limit` items) and return the ids of the registered trials.

    A trial already in the registry is not judged again (the registry is append-only and
    the id fixes the result), so a rerun resumes where the last one stopped.
    """
    if panel is None:
        from ttm.research.panel import build_panel
        panel = build_panel(root=root)
    items = plan(search)
    if limit is not None:
        items = items[:limit]
    start, end = str(panel.days[0]), str(panel.days[-1])
    ids: list[str] = []
    n_err = 0
    t0 = time.perf_counter()
    for i, (sig, spec) in enumerate(items, 1):
        tid = trial_key(sig, spec, start, end)
        tag = f"[{i}/{len(items)}] {sig.name} every {spec.rebalance_every}d"
        if registry.get(tid, root) is not None:
            ids.append(tid)
            print(f"{tag}: already registered", flush=True)
            continue
        try:
            v = court.judge(sig, panel, spec, root=root, purpose="research")
        except Exception as exc:  # noqa: BLE001  recorded, never silent
            n_err += 1
            _record_error(root, sig, spec, tid, exc)
            print(f"{tag}: ERROR {exc!r} (recorded in {ERRORS})", flush=True)
            continue
        ids.append(tid)
        print(f"{tag}: {'PASS' if v.passed else 'fail'} excess {v.ann_excess:+.1%} "
              f"dsr {v.deflated_sharpe_p:.2f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    print(f"search done: {len(ids)} trials, {n_err} errors", flush=True)
    return ids
