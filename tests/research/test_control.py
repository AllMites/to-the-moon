import pytest

from ttm.research.control import ControlError, load, set_value

SRC = """# top comment
[run]
paused = false              # keep me

[portfolio]
capital_php = 500000
min_med_value = 1000000
max_adv_frac = 0.05
max_weight = 0.15
rebalance_every = 21

[book]
# note
strategies = []

[safety]
kill = false
max_drawdown = 0.25
max_gap_vs_benchmark = 0.15

[vault]
opened = false
"""


@pytest.fixture
def f(tmp_path):
    p = tmp_path / "factory.toml"
    p.write_text(SRC, encoding="utf-8", newline="")
    return p


def test_real_file_loads():
    c = load()
    assert c.run.paused is False and c.book.strategies == ()


def test_load_values(f):
    c = load(f)
    assert c.portfolio.capital_php == 500000 and c.safety.max_drawdown == 0.25


@pytest.mark.parametrize(
    "old,new,key",
    [
        ("paused = false", "paused = 1", "run.paused"),
        ("capital_php = 500000", "capital_php = -5", "portfolio.capital_php"),
        ("max_weight = 0.15", "max_weight = 1.5", "portfolio.max_weight"),
        ("max_weight = 0.15", "max_weight = 0", "portfolio.max_weight"),
        ("rebalance_every = 21", "rebalance_every = 2.5", "portfolio.rebalance_every"),
        ("strategies = []", "strategies = [1]", "book.strategies"),
        ("kill = false", 'kill = "no"', "safety.kill"),
        ("kill = false", "kill = false\nkil = true", "safety.kil"),
        ("[vault]", "[vaul]", "vaul"),
        ("opened = false", "", "vault.opened"),
    ],
)
def test_errors_name_key(f, old, new, key):
    f.write_text(SRC.replace(old, new), encoding="utf-8")
    with pytest.raises(ControlError, match=key.replace(".", r"\.")):
        load(f)


def test_bad_toml(f):
    f.write_text("[run\n", encoding="utf-8")
    with pytest.raises(ControlError):
        load(f)


def test_set_value_keeps_everything_else(f):
    c = set_value(f, "run", "paused", True)
    assert c.run.paused is True
    assert f.read_text() == SRC.replace("paused = false", "paused = true")
    set_value(f, "safety", "max_drawdown", 0.2)
    assert load(f).safety.max_drawdown == 0.2
    assert "# keep me" in f.read_text() and "# note" in f.read_text()


def test_set_value_invalid_leaves_file(f):
    before = f.read_bytes()
    with pytest.raises(ControlError):
        set_value(f, "portfolio", "max_weight", 2)
    assert f.read_bytes() == before


def test_protected_keys(f):
    before = f.read_bytes()
    with pytest.raises(ControlError, match="approval"):
        set_value(f, "book", "strategies", ["t1"])
    with pytest.raises(ControlError, match="approval"):
        set_value(f, "vault", "opened", True, approved_by="joseph")
    assert f.read_bytes() == before
    c = set_value(f, "book", "strategies", ["t1", "t2"], approved_by="daniel")
    assert c.book.strategies == ("t1", "t2")
    assert set_value(f, "vault", "opened", True, approved_by="daniel").vault.opened is True


def test_unknown_key_refused(f):
    with pytest.raises(ControlError):
        set_value(f, "run", "pausd", True)


def test_crlf_preserved(f):
    f.write_bytes(SRC.replace("\n", "\r\n").encode())
    set_value(f, "run", "paused", True)
    assert b"\r\n" in f.read_bytes() and b"\n" not in f.read_bytes().replace(b"\r\n", b"")
