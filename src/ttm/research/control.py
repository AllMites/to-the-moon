"""Reader for control/factory.toml (PRD section 6). Standard library only."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "control" / "factory.toml"
PROTECTED = {("book", "strategies"), ("vault", "opened")}


class ControlError(ValueError):
    """The control file is invalid; the message names the bad key."""


@dataclass(frozen=True)
class Run:
    paused: bool


@dataclass(frozen=True)
class Portfolio:
    capital_php: float
    min_med_value: float
    max_adv_frac: float
    max_weight: float
    rebalance_every: int


@dataclass(frozen=True)
class Book:
    strategies: tuple[str, ...]


@dataclass(frozen=True)
class Safety:
    kill: bool
    max_drawdown: float
    max_gap_vs_benchmark: float


@dataclass(frozen=True)
class Vault:
    opened: bool


@dataclass(frozen=True)
class Control:
    run: Run
    portfolio: Portfolio
    book: Book
    safety: Safety
    vault: Vault


def _bool(v):
    return isinstance(v, bool)


def _pos(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def _frac(v):
    return _pos(v) and v <= 1


def _posint(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _strlist(v):
    return isinstance(v, list) and all(isinstance(s, str) for s in v)


# section -> key -> (check, expectation)
_SCHEMA = {
    "run": {"paused": (_bool, "a boolean")},
    "portfolio": {
        "capital_php": (_pos, "a positive number"),
        "min_med_value": (_pos, "a positive number"),
        "max_adv_frac": (_frac, "a fraction in (0, 1]"),
        "max_weight": (_frac, "a fraction in (0, 1]"),
        "rebalance_every": (_posint, "a positive integer"),
    },
    "book": {"strategies": (_strlist, "a list of strings")},
    "safety": {
        "kill": (_bool, "a boolean"),
        "max_drawdown": (_frac, "a fraction in (0, 1]"),
        "max_gap_vs_benchmark": (_frac, "a fraction in (0, 1]"),
    },
    "vault": {"opened": (_bool, "a boolean")},
}


def _build(data: dict) -> Control:
    for sec in data:
        if sec not in _SCHEMA:
            raise ControlError(f"unknown section [{sec}]")
    sections = {}
    for sec, keys in _SCHEMA.items():
        table = data.get(sec)
        if not isinstance(table, dict):
            raise ControlError(f"missing section [{sec}]")
        for k in table:
            if k not in keys:
                raise ControlError(f"unknown key {sec}.{k}")
        vals = {}
        for k, (check, want) in keys.items():
            if k not in table:
                raise ControlError(f"missing key {sec}.{k}")
            if not check(table[k]):
                raise ControlError(f"{sec}.{k} must be {want}, got {table[k]!r}")
            vals[k] = table[k]
        sections[sec] = vals
    sections["book"]["strategies"] = tuple(sections["book"]["strategies"])
    return Control(
        run=Run(**sections["run"]),
        portfolio=Portfolio(**sections["portfolio"]),
        book=Book(**sections["book"]),
        safety=Safety(**sections["safety"]),
        vault=Vault(**sections["vault"]),
    )


def _parse(text: str) -> Control:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ControlError(f"not valid TOML: {e}") from e
    return _build(data)


def load(path: str | Path | None = None) -> Control:
    p = Path(path) if path is not None else DEFAULT_PATH
    return _parse(p.read_text(encoding="utf-8"))


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    raise ControlError(f"cannot write value {value!r}")


def set_value(path, section: str, key: str, value, approved_by: str | None = None) -> Control:
    """Rewrite one value in place, keeping comments and every other line byte for byte."""
    if section not in _SCHEMA or key not in _SCHEMA[section]:
        raise ControlError(f"unknown key {section}.{key}")
    if (section, key) in PROTECTED and approved_by != "daniel":
        raise ControlError(f"{section}.{key} needs approval by daniel")
    p = Path(path)
    with open(p, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines(keepends=True)
    in_sec = False
    key_re = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)([^#\r\n]*?)(\s*(?:#[^\r\n]*)?)(\r?\n?)$")
    for i, line in enumerate(lines):
        head = re.match(r"^\s*\[([^\]]+)\]", line)
        if head:
            in_sec = head.group(1).strip() == section
            continue
        m = key_re.match(line) if in_sec else None
        if m:
            lines[i] = f"{m.group(1)}{_fmt(value)}{m.group(3)}{m.group(4)}"
            break
    else:
        raise ControlError(f"key {section}.{key} not found in {p}")
    text = "".join(lines)
    ctl = _parse(text)  # validates before anything is written
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return ctl
