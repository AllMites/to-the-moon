"""The daily paper ledger on fixture data, a temp ledger dir and a temp control file."""
import json
import shutil
from datetime import date

import polars as pl
import pytest

from ttm.data import fixtures
from ttm.portal.build import verify_chain
from ttm.research import book, control, ledger
from ttm.research.contracts import RESEARCH_START
from ttm.research.panel import build_panel
from ttm.truth import actions as actions_mod
from ttm.truth.costs import cost_frac

D1, D2, D3 = date(2020, 12, 23), date(2020, 12, 24), date(2020, 12, 25)  # fixture trades every weekday
W = {"AAA": 0.4, "BBB": 0.4}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return fixtures.build(tmp_path_factory.mktemp("store"))


@pytest.fixture
def env(tmp_path, monkeypatch):
    ctl = tmp_path / "factory.toml"
    shutil.copy(control.DEFAULT_PATH, ctl)
    control.set_value(ctl, "book", "strategies", ["t1"], approved_by="daniel")
    monkeypatch.setattr(book, "targets",
                        lambda panel, c, root=None: book.BookState(["t1"], dict(W), {"t1": 1.0}))
    return ctl, tmp_path / "ledger"


def go(env, data, day, **kw):
    ctl, led = env
    return ledger.run(day, led, root=data, control_path=ctl, **kw)


def test_first_entry(env, data):
    e = go(env, data, D1)[0]
    assert (e["day"], e["status"], e["equity"], e["bench_equity"]) == ("2020-12-23", "ok", 1.0, 1.0)
    assert e["prev_hash"] == "0" * 64 and e["positions"] == [] and e["book"] == ["t1"]
    assert {o["symbol"] for o in e["orders"]} == {"AAA", "BBB"}
    assert all(o["side"] == "buy" for o in e["orders"])
    assert ledger.verify(env[1]) == 1
    assert verify_chain(ledger.read_entries(env[1])).ok


def test_second_day_fills_at_next_open(env, data):
    first = go(env, data, D1)[0]
    e = go(env, data, D2)[0]
    assert e["prev_hash"] == first["hash"]
    held = {p["symbol"]: p["shares"] for p in e["positions"]}
    assert held == {o["symbol"]: o["shares"] for o in first["orders"]}
    panel = build_panel(RESEARCH_START, D2, purpose="live", root=data)
    t, cap = panel.days.index(D2), 500_000.0
    cash, val = cap, 0.0
    for s, q in held.items():
        j = panel.symbols.index(s)
        cash -= q * panel.open[t, j] * (1 + float(cost_frac("buy", panel.spread[t, j])))
        val += q * panel.close[t, j]
    assert e["equity"] == pytest.approx((cash + val) / cap, abs=1e-9)
    assert verify_chain(ledger.read_entries(env[1])).ok


def test_idempotent_rerun(env, data):
    go(env, data, D1)
    f = env[1] / f"{D1}.json"
    before = f.read_text(encoding="utf-8")
    assert go(env, data, D1) == []
    assert go(env, data, None, dry_run=True)[-1]["day"] == "2020-12-31"
    assert f.read_text(encoding="utf-8") == before
    assert len(list(env[1].glob("*.json"))) == 1


def test_gap_entries_then_real_day(env, data):
    first = go(env, data, D1)[0]
    out = go(env, data, date(2020, 12, 29))
    assert [e["day"] for e in out] == ["2020-12-24", "2020-12-25", "2020-12-28", "2020-12-29"]
    assert [e["status"] for e in out] == ["gap", "gap", "gap", "ok"]
    assert all(e["note"] == "missed run" and e["equity"] == first["equity"] for e in out[:3])
    assert all(e["orders"] == [] for e in out[:3])
    assert out[-1]["positions"] == []          # the missed day's orders lapsed
    assert ledger.verify(env[1]) == 5


def test_dry_run_writes_nothing(env, data):
    out = go(env, data, D1, dry_run=True)
    assert out[0]["hash"] and not env[1].exists()


def test_paused(env, data):
    go(env, data, D1)
    control.set_value(env[0], "run", "paused", True)
    e = go(env, data, D2)[0]
    assert e["status"] == "paused" and e["orders"] == [] and e["positions"]


def test_killed_flag_sells_everything(env, data):
    go(env, data, D1)
    go(env, data, D2)
    control.set_value(env[0], "safety", "kill", True)
    e = go(env, data, D3)[0]
    assert e["status"] == "killed" and "exit to index fund" in e["note"]
    assert {o["symbol"] for o in e["orders"]} == {p["symbol"] for p in e["positions"]}
    assert all(o["side"] == "sell" for o in e["orders"])


def test_drawdown_sets_kill_flag(env, data):
    control.set_value(env[0], "safety", "max_drawdown", 0.0001)
    status = []
    for d in (23, 24, 25, 28, 29, 30, 31):
        status.append(go(env, data, date(2020, 12, d))[0]["status"])
        if status[-1] == "killed":
            break
    assert status[-1] == "killed"
    assert control.load(env[0]).safety.kill is True
    last = ledger.read_entries(env[1])[-1]
    assert "drawdown" in last["note"] and all(o["side"] == "sell" for o in last["orders"])


def test_empty_book_holds_cash(env, data):
    control.set_value(env[0], "book", "strategies", [], approved_by="daniel")
    go(env, data, D1)
    e = go(env, data, D2)[0]
    assert e["orders"] == [] and e["positions"] == [] and e["equity"] == 1.0
    assert "no strategies approved" in e["note"]


def test_tampered_file_fails_verify(env, data):
    go(env, data, D1)
    go(env, data, D2)
    p = env[1] / f"{D1}.json"
    e = json.loads(p.read_text(encoding="utf-8"))
    e["equity"] = 2.0
    p.write_text(json.dumps(e), encoding="utf-8")
    with pytest.raises(ledger.LedgerError, match="2020-12-23"):
        ledger.verify(env[1])
    with pytest.raises(ledger.LedgerError):
        go(env, data, D3)


@pytest.fixture
def actions_file(data):
    path = actions_mod.actions_path(data)
    path.parent.mkdir(parents=True, exist_ok=True)

    def put(rows):
        pl.DataFrame(rows, schema=actions_mod.SCHEMA, orient="row").write_parquet(path)

    yield put
    path.unlink(missing_ok=True)


def test_split_scales_shares_and_cash_dividend_adds_cash(env, data, actions_file):
    go(env, data, D1)
    d2 = go(env, data, D2)[0]
    base = go(env, data, D3, dry_run=True)[0]
    held = {p["symbol"]: p["shares"] for p in d2["positions"]}
    assert {p["symbol"]: p["shares"] for p in base["positions"]} == held
    actions_file([("AAA", D3, "split", 2.0, None, D2, "test"),
                  ("BBB", D3, "cash_div", None, 1.5, D2, "test")])
    e = go(env, data, D3, dry_run=True)[0]
    now = {p["symbol"]: p["shares"] for p in e["positions"]}
    assert now["AAA"] == 2 * held["AAA"] and now["BBB"] == held["BBB"]
    assert e["equity"] > base["equity"]


def test_action_not_yet_public_is_ignored(env, data, actions_file):
    go(env, data, D1)
    d2 = go(env, data, D2)[0]
    actions_file([("AAA", D3, "split", 2.0, None, date(2020, 12, 30), "test")])
    e = go(env, data, D3, dry_run=True)[0]
    assert ({p["symbol"]: p["shares"] for p in e["positions"]}
            == {p["symbol"]: p["shares"] for p in d2["positions"]})
