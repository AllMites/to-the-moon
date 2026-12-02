import numpy as np

from ttm.research import signals
from ttm.research.signals import Combo, _rank_pct


def test_discovery_and_resolve():
    sigs = signals.all_signals()
    assert len(sigs) >= 30
    canon = signals.canonical()
    assert len(canon) == len({s.family for s in sigs.values()})
    a, b = list(canon.values())[:2]
    c = Combo((a, b))
    again = signals.resolve("combo", c.name, c.params())
    assert again.name == c.name
    assert signals.resolve(a.family, a.name, a.params()) == sigs[a.name]


def test_rank_pct_ignores_nan():
    x = np.array([[3.0, np.nan, 1.0, 2.0]])
    np.testing.assert_allclose(_rank_pct(x), [[1.0, np.nan, 1 / 3, 2 / 3]], equal_nan=True)
