import json
from pathlib import Path

from ttm.portal import build, verify_chain
from ttm.portal.build import GENESIS, default_paths, entry_hash, parse_idea
from ttm.portal.fixture import write as write_fixture

SCREENS = ["today", "ledger", "research", "ideas", "book", "safety"]


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    write_fixture(tmp_path / "fx")
    return tmp_path / "fx" / "control", tmp_path / "fx" / "trials", tmp_path / "fx" / "ledger"


def test_fixture_build_has_six_screens_and_trial_count(tmp_path):
    control, trials, ledger = _fixture(tmp_path)
    n_trials = len(list(trials.glob("*.json")))
    out = tmp_path / "index.html"
    model = build(out, control, trials, ledger, "fixture")
    page = out.read_text(encoding="utf-8")
    for s in SCREENS:
        assert f'id="{s}"' in page
    assert n_trials == 60 == len(model["trials"])
    assert f"{n_trials} trials" in page
    assert model["chain"]["ok"] and len(model["ledger"]) == 40
    assert len(model["ideas"]) == 6
    assert "__DATA__" not in page and "__SUMMARY__" not in page
    assert "http://" not in page.replace("http://www.w3.org", "")  # no network but fonts


def test_committed_fixture_matches_generator(tmp_path):
    """portal/fixture/ is the generator's output, so a rerun reproduces it."""
    repo = Path(__file__).resolve().parents[2]
    _control, trials, ledger = default_paths(repo, fixture=True)
    write_fixture(tmp_path / "fx")
    for d, sub in ((trials, "trials"), (ledger, "ledger")):
        assert sorted(p.name for p in d.glob("*.json")) == sorted(
            p.name for p in (tmp_path / "fx" / sub).glob("*.json"))


def test_no_prices_reach_the_page(tmp_path):
    control, trials, ledger = _fixture(tmp_path)
    out = tmp_path / "index.html"
    model = build(out, control, trials, ledger, "fixture")
    assert any(e["orders"] for e in model["ledger"])
    page = out.read_text(encoding="utf-8")
    assert "est_value" not in page
    for e in model["ledger"]:
        assert all("est_value" not in o for o in e["orders"])


def test_empty_inputs_build(tmp_path):
    out = tmp_path / "index.html"
    model = build(out, tmp_path / "none", tmp_path / "none", tmp_path / "none", "repo files")
    page = out.read_text(encoding="utf-8")
    assert all(f'id="{s}"' in page for s in SCREENS)
    assert model["trials"] == [] and model["ledger"] == [] and model["factory"] is None
    assert model["chain"]["ok"] and "0 trials" in page


def test_tampered_entry_breaks_chain(tmp_path):
    _, _, ledger = _fixture(tmp_path)
    entries = [json.loads(p.read_text()) for p in sorted(ledger.glob("*.json"))]
    assert verify_chain(entries).ok
    entries[12]["equity"] += 0.01  # someone edits a past day
    r = verify_chain(entries)
    assert not r.ok and r.broken_at == entries[12]["day"]
    assert r.per_day.count(False) >= 1 and r.per_day[11] and not r.per_day[12]


def test_rehashed_tamper_still_breaks_link():
    a = {"day": "2026-12-01", "status": "ok", "prev_hash": GENESIS, "book": [], "equity": 1.0,
         "bench_equity": 1.0, "positions": [], "orders": [], "note": ""}
    a["hash"] = entry_hash(a)
    b = {**a, "day": "2026-12-02", "prev_hash": a["hash"]}
    b["hash"] = entry_hash(b)
    assert verify_chain([a, b]).ok
    a2 = {**a, "equity": 1.5}
    a2["hash"] = entry_hash(a2)  # a careful forger recomputes the edited day's hash
    r = verify_chain([a2, b])
    assert not r.ok and r.broken_at == "2026-12-02"


def test_parse_idea_front_matter():
    meta, body = parse_idea("---\ntitle: Buybacks go up\nfrom: joseph   # who\n"
                            "status: proposed\nfamily:\ntrials: [a, b]\n---\nClaim here.\n")
    assert meta == {"title": "Buybacks go up", "from": "joseph", "status": "proposed",
                    "family": None, "trials": ["a", "b"]}
    assert body == "Claim here."


def test_buttons_open_issue_forms(tmp_path):
    from ttm.portal.build import REPO_URL

    control, trials, ledger = _fixture(tmp_path)
    out = tmp_path / "index.html"
    model = build(out, control, trials, ledger, "fixture")
    page = out.read_text(encoding="utf-8")
    assert model["repo_url"] == REPO_URL == "https://github.com/AllMites/to-the-moon"
    assert f'"repo_url":"{REPO_URL}"' in page
    assert '"/issues/new?"' in page and "template=" in page
    forms = Path(__file__).resolve().parents[2] / ".github" / "ISSUE_TEMPLATE"
    for name in ("pause", "submit-idea", "idea-status", "book", "safety", "vault"):
        assert f'form: "{name}.yml"' in page
        assert (forms / f"{name}.yml").is_file()
    assert "Tell your Claude" in page  # the sentence stays next to the button
