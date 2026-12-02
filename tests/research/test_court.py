"""The court end to end on synthetic panels: noise fails, a planted edge passes,
a look-ahead signal is caught, sealed data is refused."""
from datetime import date

import numpy as np
import pytest
from _synth import EdgeSignal, MomentumSignal, NoiseSignal, PeekSignal, make_panel

from ttm.research import court, registry, sim
from ttm.research.contracts import VaultSealed

N_NOISE = 200
# Planted edge: next-day open-to-open return gets EDGE * z per unit of a persistent
# feature z (half-life 60 days). On the 1,500 x 60 panel the top-quintile book makes
# about 27%/yr net excess at Sharpe 3.0 (EDGE) and about 12%/yr at Sharpe 1.3 (SMALL).
EDGE = 0.001
SMALL_EDGE = 0.0005


@pytest.fixture(scope="module")
def noise_panel():
    return make_panel(seed=1)


@pytest.fixture(scope="module")
def noise_search(noise_panel, tmp_path_factory):
    """200 pure-noise signals judged into one registry, with real (default) costs."""
    root = tmp_path_factory.mktemp("noise")
    verdicts = [court.judge(NoiseSignal(i), noise_panel, root=root) for i in range(N_NOISE)]
    return root, verdicts


def test_noise_rarely_passes(noise_search):
    root, verdicts = noise_search
    share = np.mean([v.passed for v in verdicts])
    assert share <= 0.05
    assert registry.count(root) == N_NOISE          # failed trials are the denominator


def test_noise_rarely_passes_without_costs(noise_panel, tmp_path, monkeypatch):
    """Costs alone sink noise; with zero costs the statistics must still hold the line."""
    monkeypatch.setattr(sim, "default_cost_fn", lambda *a: sim.zero_cost)
    verdicts = [court.judge(NoiseSignal(i), noise_panel, root=tmp_path)
                for i in range(N_NOISE)]
    assert abs(np.mean([v.ann_excess for v in verdicts])) < 0.03
    assert np.mean([v.passed for v in verdicts]) <= 0.05
    assert np.mean([v.deflated_sharpe_p >= 0.95 for v in verdicts]) <= 0.05


def test_planted_edge_is_found_after_the_noise_search(noise_search):
    root, _ = noise_search
    v = court.judge(EdgeSignal(), make_panel(seed=2, edge=EDGE), root=root)
    assert v.lookahead_ok and v.holds_liquid and v.subperiods_positive >= 3
    assert v.deflated_sharpe_p >= 0.95
    assert v.passed


def test_deflation_bites(noise_search, tmp_path):
    """A small edge passes alone but not after 200 tries were spent finding it."""
    panel = make_panel(seed=2, edge=SMALL_EDGE)
    alone = court.judge(EdgeSignal(name="small"), panel, root=tmp_path)
    root, _ = noise_search
    searched = court.judge(EdgeSignal(name="small"), panel, root=root)
    assert alone.passed
    assert searched.deflated_sharpe_p < alone.deflated_sharpe_p
    assert not searched.passed


def test_lookahead_is_caught_and_still_registered(noise_panel, tmp_path):
    v = court.judge(PeekSignal(ahead=2), noise_panel, root=tmp_path)
    assert v.ann_excess > 0.1 and v.deflated_sharpe_p >= 0.95   # would pass otherwise
    assert not v.lookahead_ok and not v.passed
    harmless = court.judge(PeekSignal(ahead=1), noise_panel, root=tmp_path)
    assert not harmless.lookahead_ok                # a leak is a leak even when it loses
    assert registry.count(tmp_path) == 2


def test_legal_signal_passes_truncation(noise_panel, tmp_path):
    assert court.judge(MomentumSignal(), noise_panel, root=tmp_path).lookahead_ok


def test_signal_cannot_write_into_the_panel(noise_panel, tmp_path):
    class Vandal:
        family, name = "cheat", "vandal"

        def params(self):
            return {}

        def scores(self, panel):
            panel.oret[:] = 0.0
            return panel.oret

    before = noise_panel.oret.copy()
    with pytest.raises(ValueError):
        court.judge(Vandal(), noise_panel, root=tmp_path)
    np.testing.assert_array_equal(noise_panel.oret, before)


def test_vault_is_refused(tmp_path):
    sealed = make_panel(300, 20, start=date(2022, 6, 1))
    assert sealed.days[-1] >= court.VAULT_START
    with pytest.raises(VaultSealed):
        court.judge(MomentumSignal(), sealed, root=tmp_path)
    assert registry.count(tmp_path, purpose=None) == 0
    v = court.judge(MomentumSignal(), sealed, root=tmp_path, purpose="vault")
    assert v.n_days > 0
    assert registry.count(tmp_path, purpose="vault") == 1
    assert registry.count(tmp_path) == 0            # vault runs do not join research


def test_research_data_cannot_be_judged_outside_the_research_count(noise_panel, tmp_path):
    """Labelling a research-window trial "vault" or "live" would keep it out of N."""
    for purpose in ("vault", "live"):
        with pytest.raises(ValueError):
            court.judge(MomentumSignal(), noise_panel, root=tmp_path, purpose=purpose)
    assert registry.count(tmp_path, purpose=None) == 0


def test_search_pbo(noise_search, tmp_path):
    root, _ = noise_search
    ids = [t.trial_id for t in registry.all_trials(root) if t.family == "noise"][:40]
    p = court.search_pbo(ids, root=root)
    assert 0.2 <= p <= 0.8                          # noise: the in-sample best is a coin flip


def test_leak_only_on_rebalance_rows_is_caught(noise_panel, tmp_path):
    """A signal that cheats only on the rows that set the book is still caught."""
    from ttm.research import build

    class SneakyPeek(PeekSignal):
        name = "sneaky"

        def scores(self, panel):
            s = MomentumSignal().scores(panel)
            if len(panel.days) == len(noise_panel.days):
                rows = build.rebalance_rows(s, noise_panel)
                rows = rows[rows < len(panel.days) - 2]
                s[rows] = panel.oret[rows + 2]
            return s

    v = court.judge(SneakyPeek(), noise_panel, root=tmp_path)
    assert not v.lookahead_ok and not v.passed
