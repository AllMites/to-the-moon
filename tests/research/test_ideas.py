from datetime import date

import pytest

from ttm.research import ideas
from ttm.research.ideas import IdeaError, add_trial, list_ideas, new_idea, set_status

BODY = "Buybacks signal cheap stock.\nMight just be noise."


def test_round_trip(tmp_path):
    p = new_idea("Buybacks go up!", BODY, "joseph", day=date(2026, 12, 3), dir=tmp_path)
    assert p.name == "2026-12-03-buybacks-go-up.md"
    (i,) = list_ideas(tmp_path)
    assert (i.title, i.from_, i.status, i.family, i.trials) == (
        "Buybacks go up!",
        "joseph",
        "proposed",
        "",
        (),
    )
    assert i.body.strip() == BODY
    set_status(p, "approved")
    set_status(p, "running")
    add_trial(p, "t-001")
    add_trial(p, "t-002")
    add_trial(p, "t-002")
    i = set_status(p, "passed")
    assert i.status == "passed" and i.trials == ("t-001", "t-002")
    assert i.body.strip() == BODY


def test_no_overwrite(tmp_path):
    day = date(2026, 1, 1)
    names = [new_idea("x", "b", "daniel", day=day, dir=tmp_path).name for _ in range(3)]
    assert names == ["2026-01-01-x.md", "2026-01-01-x-2.md", "2026-01-01-x-3.md"]


def test_readme_not_idea(tmp_path):
    (tmp_path / "README.md").write_text("# Idea queue\n")
    assert list_ideas(tmp_path) == []


@pytest.mark.parametrize(
    "path",
    [
        ["running"],
        ["passed"],
        ["proposed"],
        ["approved", "passed"],
        ["approved", "proposed"],
        ["dead", "approved"],
        ["approved", "running", "passed", "dead"],
        ["approved", "running", "passed", "running"],
    ],
)
def test_forbidden_moves(tmp_path, path):
    p = new_idea("t", "b", "agent", dir=tmp_path)
    with pytest.raises(IdeaError):
        for s in path:
            set_status(p, s)


def test_validation(tmp_path):
    with pytest.raises(IdeaError):
        new_idea("t", "b", "bob", dir=tmp_path)
    with pytest.raises(IdeaError):
        new_idea(" ", "b", "daniel", dir=tmp_path)
    p = new_idea("t", "b", "daniel", dir=tmp_path)
    with pytest.raises(IdeaError):
        add_trial(p, "bad id]")
    with pytest.raises(IdeaError):
        set_status(p, "bogus")


def test_body_and_comments_untouched(tmp_path):
    p = tmp_path / "2026-01-01-a.md"
    text = (
        "---\ntitle: A\nfrom: joseph      # who\nstatus: proposed\nfamily:\n"
        "trials: []\n---\nClaim: a: b --- c\n\nMore.\n"
    )
    p.write_text(text, encoding="utf-8", newline="")
    set_status(p, "approved")
    add_trial(p, "t1")
    out = p.read_text()
    assert out == text.replace("proposed", "approved").replace("trials: []", "trials: [t1]")


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ideas, "DEFAULT_DIR", tmp_path)
    assert ideas.main(["add", "--title", "T", "--from", "daniel", "--body", "claim"]) == 0
    capsys.readouterr()
    assert ideas.main(["list"]) == 0
    assert "proposed" in capsys.readouterr().out


def test_real_queue_parses():
    list_ideas()
