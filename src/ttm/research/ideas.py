"""Idea queue: one markdown file per idea under control/ideas/ (see its README)."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "control" / "ideas"
STATUSES = ("proposed", "approved", "running", "passed", "dead")
MOVES = {
    "proposed": {"approved", "dead"},
    "approved": {"running", "dead"},
    "running": {"passed", "dead"},
    "passed": set(),
    "dead": set(),
}
FROM = ("daniel", "joseph", "agent")


class IdeaError(ValueError):
    pass


@dataclass(frozen=True)
class Idea:
    file: Path
    title: str
    from_: str
    status: str
    family: str
    trials: tuple[str, ...]
    body: str


def _split(text: str) -> tuple[list[str], str]:
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        raise IdeaError("missing front matter")
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return lines[1:i], "\n".join(lines[i + 1 :])
    raise IdeaError("unterminated front matter")


def _fields(head: list[str]) -> dict[str, str]:
    out = {}
    for line in head:
        if not line.strip():
            continue
        k, sep, v = line.partition(":")
        if not sep:
            raise IdeaError(f"bad front matter line: {line!r}")
        out[k.strip()] = re.sub(r"\s+#.*$", "", v).strip()
    return out


def _list(v: str) -> tuple[str, ...]:
    if not (v.startswith("[") and v.endswith("]")):
        raise IdeaError(f"trials must be an inline list, got {v!r}")
    return tuple(s.strip().strip("\"'") for s in v[1:-1].split(",") if s.strip())


def _read(file: Path) -> Idea:
    text = Path(file).read_text(encoding="utf-8").replace("\r\n", "\n")
    head, body = _split(text)
    f = _fields(head)
    if f.get("status") not in STATUSES:
        raise IdeaError(f"{file}: bad status {f.get('status')!r}")
    return Idea(
        file=Path(file),
        title=f.get("title", ""),
        from_=f.get("from", ""),
        status=f["status"],
        family=f.get("family", ""),
        trials=_list(f.get("trials", "[]")),
        body=body,
    )


def _edit_head(file: Path, key: str, value: str) -> None:
    """Replace one front matter value; the body is carried through untouched."""
    path = Path(file)
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if lines[0].strip() != "---" or end is None:
        raise IdeaError("bad front matter")
    for i in range(1, end):
        if lines[i].partition(":")[0].strip() == key:
            lines[i] = f"{key}: {value}"
            break
    else:
        lines.insert(end, f"{key}: {value}")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(nl.join(lines))


def list_ideas(dir: str | Path | None = None) -> list[Idea]:
    d = Path(dir) if dir is not None else DEFAULT_DIR
    return [_read(p) for p in sorted(d.glob("*.md")) if p.name.lower() != "readme.md"]


def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s[:60].strip("-") or "idea"


def new_idea(title, body, from_, day=None, dir=None) -> Path:
    if from_ not in FROM:
        raise IdeaError(f"from must be one of {FROM}, got {from_!r}")
    if not title.strip() or not body.strip():
        raise IdeaError("title and body are required")
    title = " ".join(title.split())
    d = Path(dir) if dir is not None else DEFAULT_DIR
    d.mkdir(parents=True, exist_ok=True)
    day = day or date.today()
    stem = f"{day.isoformat()}-{_slug(title)}"
    path = d / f"{stem}.md"
    n = 2
    while path.exists():
        path = d / f"{stem}-{n}.md"
        n += 1
    head = f"---\ntitle: {title}\nfrom: {from_}\nstatus: proposed\nfamily:\ntrials: []\n---\n"
    with open(path, "x", encoding="utf-8", newline="") as f:
        f.write(head + body.rstrip("\n") + "\n")
    return path


def set_status(file, status: str) -> Idea:
    cur = _read(Path(file)).status
    if status not in STATUSES:
        raise IdeaError(f"unknown status {status!r}")
    if status not in MOVES[cur]:
        raise IdeaError(f"cannot move {cur} to {status}")
    _edit_head(file, "status", status)
    return _read(Path(file))


def add_trial(file, trial_id: str) -> Idea:
    if not re.fullmatch(r"[\w.\-:]+", trial_id):
        raise IdeaError(f"bad trial id {trial_id!r}")
    trials = _read(Path(file)).trials
    if trial_id in trials:
        return _read(Path(file))
    _edit_head(file, "trials", "[" + ", ".join((*trials, trial_id)) + "]")
    return _read(Path(file))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ttm.research.ideas")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    a = sub.add_parser("add")
    a.add_argument("--title", required=True)
    a.add_argument("--from", dest="from_", required=True, choices=FROM)
    a.add_argument("--body", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "list":
        for i in list_ideas():
            print(f"{i.status:9} {i.from_:7} {i.file.name}  {i.title}")
    else:
        print(new_idea(args.title, args.body, args.from_))
    return 0


if __name__ == "__main__":
    sys.exit(main())
