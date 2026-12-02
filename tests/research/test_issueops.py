import json
import re
import shutil
from pathlib import Path

import pytest

from ttm.research import control, ideas, issueops
from ttm.research.issueops import Action, IssueOpsError, Refused, apply, parse

REPO = Path(__file__).resolve().parents[2]
FORMS_DIR = REPO / ".github" / "ISSUE_TEMPLATE"
DANIEL, JOSEPH, STRANGER = "AllMites", "josephasis235", "someone-else"
PASSED = "a" * 40
FAILED = "b" * 40

# Bodies as GitHub renders a submitted issue form: '### <label>', blank line, value.
BODIES = {
    "pause": "### Pause or resume\n\npause\n",
    "submit-idea": (
        "### Title\n\nCompanies that buy back shares go up\n\n"
        "### Claim\n\nFirms that announce buybacks beat the index fund over a year.\n\n"
        "### Why it might be true\n\nManagement thinks the stock is cheap.\n"
        "They put money behind it.\n\n"
        "### Why it might not\n\n_No response_\n"
    ),
    "idea-status": "### Idea file\n\n2026-12-03-test-idea.md\n\n### New status\n\napproved\n",
    "book": f"### Add or remove\n\nadd\n\n### Trial id\n\n{PASSED}\n",
    "safety": "### Setting\n\nkill\n\n### New value\n\non\n",
    "vault": "### Confirm\n\nOPEN\n",
}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "control" / "ideas").mkdir(parents=True)
    shutil.copy(REPO / "control" / "factory.toml", root / "control" / "factory.toml")
    (root / "control" / "ideas" / "README.md").write_text("# Idea queue\n", encoding="utf-8")
    (root / "control" / "ideas" / "2026-12-03-test-idea.md").write_text(
        "---\ntitle: Test idea\nfrom: joseph\nstatus: proposed\nfamily:\ntrials: []\n---\n"
        "Claim here.\n", encoding="utf-8")
    trials = root / "research" / "trials"
    trials.mkdir(parents=True)
    for tid, ok in ((PASSED, True), (FAILED, False)):
        (trials / f"{tid}.json").write_text(
            json.dumps({"trial_id": tid, "verdict": {"passed": ok}}), encoding="utf-8")
    return root


def toml(repo):
    return control.load(repo / "control" / "factory.toml")


def act(name, **fields):
    return Action(name, fields)


# ---------------------------------------------------------------- forms and parsing

def _form_labels(path: Path) -> tuple[str, list[str]]:
    text = path.read_text(encoding="utf-8")
    gh_label = re.search(r'^labels:\s*\["([^"]+)"\]', text, re.MULTILINE).group(1)
    fields = []
    for block in re.split(r"^\s*- type:", text, flags=re.MULTILINE)[1:]:
        kind = block.split("\n", 1)[0].strip()
        if kind == "markdown":
            continue
        fields.append(re.search(r"^\s+label:\s*(.+?)\s*$", block, re.MULTILINE).group(1))
    return gh_label, fields


def test_every_action_has_a_form_with_matching_label_and_headings():
    assert "blank_issues_enabled: false" in (FORMS_DIR / "config.yml").read_text()
    for name, headings in issueops.FORMS.items():
        gh_label, fields = _form_labels(FORMS_DIR / f"{name}.yml")
        assert gh_label == f"control:{name}"
        assert fields == list(headings)


def test_parse_each_form():
    assert parse(BODIES["pause"], "control:pause") == act("pause", run="pause")
    idea = parse(BODIES["submit-idea"], "control:submit-idea")
    assert idea.fields == {
        "idea_title": "Companies that buy back shares go up",
        "claim": "Firms that announce buybacks beat the index fund over a year.",
        "why_true": "Management thinks the stock is cheap.\nThey put money behind it.",
        "why_not": "",
    }
    assert parse(BODIES["idea-status"], "control:idea-status").fields == {
        "idea_file": "2026-12-03-test-idea.md", "status": "approved"}
    assert parse(BODIES["book"], "control:book").fields == {"change": "add", "trial_id": PASSED}
    assert parse(BODIES["safety"], "control:safety").fields == {"setting": "kill", "value": "on"}
    assert parse(BODIES["vault"].replace("\n", "\r\n"), "vault").fields == {"confirm": "OPEN"}


def test_parse_ignores_fake_headings_inside_values_and_unknown_labels():
    body = "### Title\n\nReal title\n\n### Claim\n\nline one\n### Hacked\nline two\n"
    a = parse(body, "control:submit-idea")
    assert a.fields["idea_title"] == "Real title"
    assert a.fields["claim"] == "line one\n### Hacked\nline two"
    with pytest.raises(IssueOpsError):
        parse(body, "control:rm-rf")
    with pytest.raises(IssueOpsError):
        parse(body, "bug")


# ---------------------------------------------------------------- authorization

@pytest.mark.parametrize("name", ["book", "vault"])
def test_joseph_refused_on_daniel_only(repo, name):
    before = (repo / "control" / "factory.toml").read_bytes()
    with pytest.raises(Refused):
        apply(parse(BODIES[name], f"control:{name}"), JOSEPH, repo)
    assert (repo / "control" / "factory.toml").read_bytes() == before


@pytest.mark.parametrize("name", list(BODIES))
def test_strangers_refused_everywhere(repo, name):
    with pytest.raises(Refused):
        apply(parse(BODIES[name], f"control:{name}"), STRANGER, repo)


def test_joseph_can_turn_kill_on_but_not_off_or_change_limits(repo):
    apply(act("safety", setting="kill", value="on"), JOSEPH, repo)
    assert toml(repo).safety.kill is True
    with pytest.raises(Refused):
        apply(act("safety", setting="kill", value="off"), JOSEPH, repo)
    with pytest.raises(Refused):
        apply(act("safety", setting="max_drawdown", value="40%"), JOSEPH, repo)
    assert toml(repo).safety.kill is True and toml(repo).safety.max_drawdown == 0.25
    apply(act("safety", setting="kill", value="off"), DANIEL, repo)
    assert toml(repo).safety.kill is False


def test_joseph_allowed_on_shared_actions(repo):
    assert "paused" in apply(act("pause", run="pause"), JOSEPH, repo)
    assert toml(repo).run.paused is True
    apply(act("pause", run="RESUME"), DANIEL, repo)
    assert toml(repo).run.paused is False
    msg = apply(parse(BODIES["submit-idea"], "control:submit-idea"), JOSEPH, repo)
    new = [i for i in ideas.list_ideas(repo / "control" / "ideas") if i.title.startswith("Comp")]
    assert len(new) == 1 and new[0].from_ == "joseph" and new[0].status == "proposed"
    assert new[0].file.name in msg and "Why it might be true" in new[0].body
    apply(parse(BODIES["idea-status"], "control:idea-status"), JOSEPH, repo)
    assert ideas._read(repo / "control" / "ideas" / "2026-12-03-test-idea.md").status == "approved"


# ---------------------------------------------------------------- values

@pytest.mark.parametrize("action", [
    act("pause", run="stop"),
    act("pause", run=""),
    act("safety", setting="kill", value="maybe"),
    act("safety", setting="max_drawdown", value="0%"),
    act("safety", setting="max_drawdown", value="150%"),
    act("safety", setting="max_drawdown", value="__import__('os')"),
    act("safety", setting="capital_php", value="10"),
    act("idea-status", idea_file="../factory.toml", status="approved"),
    act("idea-status", idea_file="README.md", status="approved"),
    act("idea-status", idea_file="nope.md", status="approved"),
    act("idea-status", idea_file="2026-12-03-test-idea.md", status="passed"),  # bad move
    act("idea-status", idea_file="2026-12-03-test-idea.md", status="proposed"),
    act("book", change="add", trial_id="c" * 40),  # no such trial
    act("book", change="add", trial_id="../../etc/passwd"),
    act("book", change="remove", trial_id=PASSED),  # not in the book
    act("book", change="swap", trial_id=PASSED),
    act("vault", confirm="open"),
    act("submit-idea", idea_title="x" * 200, claim="c", why_true="w"),
    act("submit-idea", idea_title="Title", claim="", why_true="w"),
])
def test_invalid_values_refused(repo, action):
    before = (repo / "control" / "factory.toml").read_bytes()
    with pytest.raises(IssueOpsError):
        apply(action, DANIEL, repo)
    assert (repo / "control" / "factory.toml").read_bytes() == before


def test_book_add_of_failed_trial_refused(repo):
    with pytest.raises(IssueOpsError, match="did not pass"):
        apply(act("book", change="add", trial_id=FAILED), DANIEL, repo)
    assert toml(repo).book.strategies == ()


def test_apply_edits_factory_toml(repo):
    path = repo / "control" / "factory.toml"
    original = path.read_text(encoding="utf-8")
    apply(parse(BODIES["book"], "control:book"), DANIEL, repo)
    assert toml(repo).book.strategies == (PASSED,)
    with pytest.raises(IssueOpsError, match="already"):
        apply(act("book", change="add", trial_id=PASSED), DANIEL, repo)
    apply(act("safety", setting="max_drawdown", value="20%"), DANIEL, repo)
    apply(act("safety", setting="max_weight", value="12.5"), DANIEL, repo)
    apply(parse(BODIES["vault"], "control:vault"), DANIEL, repo)
    c = toml(repo)
    assert c.safety.max_drawdown == 0.2 and c.portfolio.max_weight == 0.125 and c.vault.opened
    with pytest.raises(IssueOpsError, match="already open"):
        apply(act("vault", confirm="OPEN"), DANIEL, repo)
    apply(act("book", change="remove", trial_id=PASSED), DANIEL, repo)
    assert toml(repo).book.strategies == ()
    # comments and every untouched line survive
    new = path.read_text(encoding="utf-8").splitlines()
    old = original.splitlines()
    changed = [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]
    assert len(changed) == 3
    assert all(old[i].partition("#")[2] == new[i].partition("#")[2] for i in changed)


def test_cli_exit_codes(repo, tmp_path, capsys):
    body = tmp_path / "body.md"
    body.write_text(BODIES["pause"], encoding="utf-8")
    args = ["--label", "control:pause", "--body-file", str(body), "--repo", str(repo)]
    assert issueops.main([*args, "--author", JOSEPH]) == 0
    assert "paused" in capsys.readouterr().out
    assert issueops.main([*args, "--author", STRANGER]) == 1
    assert capsys.readouterr().out.startswith("Refused")
    body.write_text("### Pause or resume\n\nexplode\n", encoding="utf-8")
    assert issueops.main([*args, "--author", DANIEL]) == 2
    assert capsys.readouterr().out.startswith("Not applied")


def test_workflow_never_interpolates_issue_text_into_scripts():
    wf = (REPO / ".github" / "workflows" / "control.yml").read_text(encoding="utf-8")
    run_blocks = re.findall(r"run: \|\n((?:\s{10}.*\n|\s*\n)+)", wf)
    assert len(run_blocks) >= 5
    for block in run_blocks:
        assert "${{" not in block
    assert "ISSUE_BODY: ${{ github.event.issue.body }}" in wf
    assert "github.event.issue.title" not in wf
