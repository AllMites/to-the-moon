"""The search runner on a synthetic panel and a temp registry. No network, no real data."""
import json
from datetime import date
from itertools import combinations

import pytest
from _synth import MomentumSignal, make_panel

from ttm.research import registry, search, signals
from ttm.research.contracts import BuildSpec

TIMING = {"turn_of_month", "sell_in_may"}


@pytest.fixture(scope="module")
def panel():
    return make_panel(400, 30, seed=3, start=date(2013, 1, 1))


def test_plan_is_fixed_unique_and_complete():
    items = search.plan()
    keys = [search.trial_key(s, spec) for s, spec in items]
    assert len(set(keys)) == len(keys)

    sigs = signals.all_signals().values()
    n_single = sum({"turn_of_month": 1, "sell_in_may": 1}.get(s.family, 2) for s in sigs)
    n_combo = len(list(combinations([f for f in signals.canonical() if f not in TIMING], 2)))
    assert len(items) == n_single + n_combo

    singles = [(s, spec) for s, spec in items if s.family != "combo"]
    combos = [(s, spec) for s, spec in items if s.family == "combo"]
    assert len(combos) == n_combo
    assert {spec.rebalance_every for s, spec in singles if s.family == "turn_of_month"} == {1}
    assert {spec.rebalance_every for s, spec in singles if s.family == "sell_in_may"} == {21}
    assert {spec.rebalance_every for s, spec in singles if s.family not in TIMING} == {21, 63}
    assert {spec.rebalance_every for _, spec in combos} == {21}
    assert not any(p.family in TIMING for s, _ in combos for p in s.parts)
    # Other BuildSpec fields stay at their defaults.
    assert all(spec == BuildSpec(rebalance_every=spec.rebalance_every) for _, spec in items)
    # Same list, same order, every time it is asked for.
    assert [search.trial_key(s, spec) for s, spec in search.plan()] == keys


def test_run_limit_registers_and_is_idempotent(panel, tmp_path):
    ids = search.run(panel, root=tmp_path, limit=4)
    assert len(ids) == 4 == len(set(ids))
    assert registry.count(tmp_path) == 4
    again = search.run(panel, root=tmp_path, limit=4)
    assert again == ids
    assert registry.count(tmp_path) == 4
    expect = [search.trial_key(s, spec, panel.days[0], panel.days[-1])
              for s, spec in search.plan()[:4]]
    assert ids == expect


def test_raising_signal_is_recorded_not_skipped(panel, tmp_path, monkeypatch):
    class Boom:
        family, name = "boom", "boom_1"

        def params(self):
            return {}

        def scores(self, panel):
            raise RuntimeError("kaput")

    spec = BuildSpec()
    monkeypatch.setattr(search, "plan", lambda search=1: [(Boom(), spec), (MomentumSignal(), spec)])
    ids = search.run(panel, root=tmp_path)
    assert len(ids) == 1 and registry.count(tmp_path) == 1
    lines = (registry.trials_dir(tmp_path) / search.ERRORS).read_text("utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["name"] == "boom_1" and "kaput" in rec["error"]
    assert rec["trial_id"] == search.trial_key(Boom(), spec, panel.days[0], panel.days[-1])
    # The errors file is not mistaken for a trial record.
    assert all(t.name != "boom_1" for t in registry.all_trials(tmp_path))


def test_search_2_plan_is_slow_singles_only():
    from ttm.research import search, signals
    p = search.plan(2)
    n = sum(1 for s in signals.all_signals().values() if s.family not in search.TIMING_REBALANCE)
    assert len(p) == n * len(search.SLOW_REBALANCE)
    assert {spec.rebalance_every for _, spec in p} == set(search.SLOW_REBALANCE)
    assert all(sig.family != "combo" for sig, _ in p)
