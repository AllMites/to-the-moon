"""Portal buttons through GitHub issues (decision 41).

A portal button opens a pre-filled issue form (.github/ISSUE_TEMPLATE/<action>.yml, label
control:<action>). The control workflow passes the issue body, label and author here:
parse() reads the form markdown, apply() checks the author and every value, then edits
control/ through control.set_value or the ideas functions. Issue text is only ever matched
against fixed patterns and lists; it is never executed or evaluated.

CLI: python -m ttm.research.issueops --label L --author A --body-file F [--repo R]
prints the result and exits 0, or prints the reason and exits 1 (refused) or 2 (invalid).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ttm.research import control, ideas

DANIEL = "AllMites"
JOSEPH = "josephasis235"
PEOPLE = {DANIEL: "daniel", JOSEPH: "joseph"}
BOTH = frozenset(PEOPLE)
DANIEL_ONLY = frozenset({DANIEL})

# Who may do what. "safety:kill-on" is the one safety change either person may make.
AUTH = {
    "pause": BOTH,
    "submit-idea": BOTH,
    "idea-status": BOTH,
    "book": DANIEL_ONLY,
    "safety:kill-on": BOTH,
    "safety": DANIEL_ONLY,
    "vault": DANIEL_ONLY,
}

# action -> {form heading (the field's label in the YAML form): field key}
FORMS = {
    "pause": {"Pause or resume": "run"},
    "submit-idea": {"Title": "idea_title", "Claim": "claim",
                    "Why it might be true": "why_true", "Why it might not": "why_not"},
    "idea-status": {"Idea file": "idea_file", "New status": "status"},
    "book": {"Add or remove": "change", "Trial id": "trial_id"},
    "safety": {"Setting": "setting", "New value": "value"},
    "vault": {"Confirm": "confirm"},
}

# safety setting -> (control section, key)
LIMITS = {
    "max_drawdown": ("safety", "max_drawdown"),
    "max_gap_vs_benchmark": ("safety", "max_gap_vs_benchmark"),
    "max_weight": ("portfolio", "max_weight"),
}
MAX_TITLE, MAX_TEXT = 120, 4000
TRIAL_RE = re.compile(r"[0-9a-f]{40}")
IDEA_FILE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,150}\.md")
PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d{1,4})?)\s*%?")


class IssueOpsError(ValueError):
    """Invalid input: unknown label, missing field, bad value."""


class Refused(IssueOpsError):
    """The author may not make this change."""


@dataclass(frozen=True)
class Action:
    name: str
    fields: dict[str, str] = field(default_factory=dict)


def action_name(label: str) -> str:
    name = label.strip()
    name = name.removeprefix("control:")
    if name not in FORMS:
        raise IssueOpsError(f"unknown control label {label!r}")
    return name


def parse(issue_body: str, label: str) -> Action:
    """Read an issue-form body: '### Heading' lines, each followed by its value."""
    name = action_name(label)
    headings = FORMS[name]
    fields: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []

    def flush():
        if current is not None and headings[current] not in fields:
            value = "\n".join(buf).strip()
            fields[headings[current]] = "" if value == "_No response_" else value

    for line in (issue_body or "").replace("\r\n", "\n").split("\n"):
        # Only the form's own headings start a field, so a '###' typed inside a value
        # stays part of that value; the first occurrence of a heading wins.
        m = re.match(r"^###\s+(.+?)\s*$", line)
        if m and m.group(1) in headings:
            flush()
            current, buf = m.group(1), []
        elif current is not None:
            buf.append(line)
    flush()
    return Action(name, fields)


# ---------------------------------------------------------------- checks

def _need(action: Action, key: str) -> str:
    v = action.fields.get(key, "").strip()
    if not v:
        raise IssueOpsError(f"the field {key!r} is empty")
    return v


def _word(action: Action, key: str, allowed: tuple[str, ...]) -> str:
    v = _need(action, key).lower()
    if v not in allowed:
        raise IssueOpsError(f"{key} must be one of {', '.join(allowed)}, got {v[:40]!r}")
    return v


def _percent(raw: str) -> float:
    m = PERCENT_RE.fullmatch(raw.strip())
    if not m:
        raise IssueOpsError(f"a limit must be a percent like 20%, got {raw[:40]!r}")
    x = float(m.group(1))
    if not 0 < x <= 100:
        raise IssueOpsError(f"a limit must be above 0% and at most 100%, got {raw[:40]!r}")
    return round(x / 100, 6)


def _rule(action: Action) -> str:
    if action.name == "safety":
        setting = action.fields.get("setting", "").strip().lower()
        value = action.fields.get("value", "").strip().lower()
        if setting == "kill" and value == "on":
            return "safety:kill-on"
    return action.name


def authorize(action: Action, author: str) -> str:
    """Return the rule key that allowed the author, or raise Refused."""
    if author not in PEOPLE:
        raise Refused(f"{author} is not Daniel or Joseph, so this repo does not accept "
                      "control changes from them")
    rule = _rule(action)
    if author not in AUTH[rule]:
        raise Refused(f"only Daniel (AllMites) can do this ({rule}); {author} cannot")
    return rule


def _trial(repo: Path, trial_id: str) -> dict:
    if not TRIAL_RE.fullmatch(trial_id):
        raise IssueOpsError(f"a trial id is 40 lowercase hex characters, got {trial_id[:60]!r}")
    p = repo / "research" / "trials" / f"{trial_id}.json"
    if not p.is_file():
        raise IssueOpsError(f"no trial {trial_id} in research/trials/")
    return json.loads(p.read_text(encoding="utf-8"))


def _idea_file(repo: Path, name: str) -> Path:
    name = name.strip().strip("`")
    name = name.removeprefix("control/ideas/")
    if not IDEA_FILE_RE.fullmatch(name) or name.lower() == "readme.md":
        raise IssueOpsError(f"not an idea file name: {name[:80]!r}")
    p = repo / "control" / "ideas" / name
    if not p.is_file():
        raise IssueOpsError(f"no idea file control/ideas/{name}")
    return p


# ---------------------------------------------------------------- apply

def apply(action: Action, author: str, repo_root) -> str:
    """Check the author and the values, make the change, return a short result message."""
    repo = Path(repo_root)
    authorize(action, author)
    toml = repo / "control" / "factory.toml"
    approved = "daniel" if author == DANIEL else None
    try:
        return _apply(action, author, repo, toml, approved)
    except (control.ControlError, ideas.IdeaError) as e:
        raise IssueOpsError(str(e)) from e


def _apply(action: Action, author: str, repo: Path, toml: Path, approved) -> str:
    name = action.name
    if name == "pause":
        run = _word(action, "run", ("pause", "resume"))
        control.set_value(toml, "run", "paused", run == "pause")
        return "The daily run is paused." if run == "pause" else "The daily run is resumed."

    if name == "submit-idea":
        title = " ".join(_need(action, "idea_title").split())
        if len(title) > MAX_TITLE:
            raise IssueOpsError(f"the title is longer than {MAX_TITLE} characters")
        claim, why = _need(action, "claim"), _need(action, "why_true")
        why_not = action.fields.get("why_not", "").strip()
        for part in (claim, why, why_not):
            if len(part) > MAX_TEXT:
                raise IssueOpsError(f"a field is longer than {MAX_TEXT} characters")
        body = f"Claim: {claim}\n\nWhy it might be true: {why}\n"
        if why_not:
            body += f"\nWhy it might not: {why_not}\n"
        path = ideas.new_idea(title, body, PEOPLE[author], dir=repo / "control" / "ideas")
        return f"Idea filed as control/ideas/{path.name} (status: proposed)."

    if name == "idea-status":
        p = _idea_file(repo, _need(action, "idea_file"))
        status = _word(action, "status", tuple(s for s in ideas.STATUSES if s != "proposed"))
        idea = ideas.set_status(p, status)
        return f"Idea '{idea.title}' is now {status}."

    if name == "book":
        change = _word(action, "change", ("add", "remove"))
        tid = _need(action, "trial_id").lower()
        book = list(control.load(toml).book.strategies)
        if change == "add":
            t = _trial(repo, tid)
            if (t.get("verdict") or {}).get("passed") is not True:
                raise IssueOpsError(f"trial {tid[:8]} did not pass, so it cannot enter the book")
            if tid in book:
                raise IssueOpsError(f"trial {tid[:8]} is already in the book")
            book.append(tid)
        else:
            if tid not in book:
                raise IssueOpsError(f"trial {tid[:8]} is not in the book")
            book.remove(tid)
        control.set_value(toml, "book", "strategies", book, approved_by=approved)
        verb = "added to" if change == "add" else "removed from"
        return f"Trial {tid[:8]} {verb} the book ({len(book)} in the book now)."

    if name == "safety":
        setting = _word(action, "setting", ("kill", *LIMITS))
        if setting == "kill":
            on = _word(action, "value", ("on", "off")) == "on"
            control.set_value(toml, "safety", "kill", on)
            return "Kill switch is ON: everything stops." if on else "Kill switch is off."
        x = _percent(_need(action, "value"))
        sec, key = LIMITS[setting]
        control.set_value(toml, sec, key, x)
        return f"{setting} set to {x * 100:g}%."

    if name == "vault":
        if _need(action, "confirm") != "OPEN":
            raise IssueOpsError("type OPEN in capitals to confirm")
        if control.load(toml).vault.opened:
            raise IssueOpsError("the sealed data is already open")
        control.set_value(toml, "vault", "opened", True, approved_by=approved)
        return "The sealed data is open. It cannot be sealed again."

    raise IssueOpsError(f"unknown action {name!r}")  # pragma: no cover - FORMS guards this


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ttm.research.issueops")
    ap.add_argument("--label", required=True)
    ap.add_argument("--author", required=True)
    ap.add_argument("--body-file", required=True)
    ap.add_argument("--repo", default=".")
    a = ap.parse_args(argv)
    try:
        body = Path(a.body_file).read_text(encoding="utf-8")
        msg = apply(parse(body, a.label), a.author, a.repo)
    except Refused as e:
        print(f"Refused: {e}.")
        return 1
    except IssueOpsError as e:
        print(f"Not applied: {e}.")
        return 2
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
