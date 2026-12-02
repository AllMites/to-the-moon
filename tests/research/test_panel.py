from datetime import date

import numpy as np
import pytest

from ttm.data import fixtures
from ttm.research.contracts import VAULT_START, VaultSealed
from ttm.research.panel import build_panel


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixtures.build(tmp_path_factory.mktemp("store"))


def test_panel_shapes_and_truncation(root):
    p = build_panel(end=date(2020, 12, 31), root=root)
    t, n = len(p.days), len(p.symbols)
    assert p.close.shape == p.ret.shape == p.listed.shape == (t, n)
    assert p.bench_ret.shape == (t,)
    assert all(v.shape == (t,) for v in p.macro.values()) and p.macro
    # A panel built to an earlier end equals the long panel cut at that day (no look-ahead).
    cut = date(2016, 6, 30)
    short = build_panel(end=cut, root=root)
    k = len(short.days) - 1
    long_cut = p.upto(k)
    assert long_cut.days == short.days
    cols = [p.symbols.index(s) for s in short.symbols]
    for name in ("close", "ret", "oret", "med_value", "spread", "board_lot"):
        np.testing.assert_allclose(getattr(long_cut, name)[:, cols], getattr(short, name),
                                   equal_nan=True)
    np.testing.assert_array_equal(long_cut.listed[:, cols], short.listed)


def test_delisted_name_stops_being_listed(root):
    p = build_panel(end=date(2020, 12, 31), root=root)
    k = p.symbols.index("DDD")  # fixture failure, delisted 2015-03-31
    assert p.listed[p.days.index(date(2015, 3, 2)), k]
    assert not p.listed[-1, k]


def test_vault_is_sealed(root, tmp_path):
    with pytest.raises(VaultSealed):
        build_panel(end=VAULT_START, root=root)
    closed = tmp_path / "factory.toml"
    closed.write_text("[vault]\nopened = false\n")
    with pytest.raises(VaultSealed):
        build_panel(end=date(2024, 1, 1), purpose="vault", root=root, control=closed)
    closed.write_text("[vault]\nopened = true\n")
    build_panel(end=date(2024, 1, 1), purpose="vault", root=root, control=closed)
