"""Append-only trial registry: <data root>/trials/<trial_id>.json + <trial_id>.npy.

The .npy holds the trial's daily net excess returns over the panel rows (NaN before the
book is invested). The JSON is written last with exclusive create, so it is the commit
marker: a trial exists when its JSON exists, and an existing JSON is never rewritten.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ttm.data.store import default_root
from ttm.research.contracts import TRIALS_DIR, Trial


def trials_dir(root: Path | str | None = None) -> Path:
    return Path(root if root is not None else default_root()) / TRIALS_DIR


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def trial_id(family: str, name: str, params: dict, spec: dict, start: str, end: str) -> str:
    key = {"family": family, "name": name, "params": params, "spec": spec,
           "start": str(start), "end": str(end)}
    return hashlib.sha1(_canon(key).encode("utf-8")).hexdigest()


def get(tid: str, root: Path | str | None = None) -> Trial | None:
    p = trials_dir(root) / f"{tid}.json"
    if not p.exists():
        return None
    return Trial(**json.loads(p.read_text("utf-8")))


def register(*, family: str, name: str, params: dict, spec: dict, start: str, end: str,
             purpose: str, idea: str | None, verdict: dict, excess: np.ndarray,
             root: Path | str | None = None) -> str:
    """Append one trial. If its id already exists, return the id and change nothing."""
    tid = trial_id(family, name, params, spec, start, end)
    d = trials_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    js = d / f"{tid}.json"
    if js.exists():
        return tid
    rec = Trial(trial_id=tid, family=family, name=name,
                params=json.loads(_canon(params)), spec=json.loads(_canon(spec)),
                start=str(start), end=str(end), purpose=purpose, idea=idea,
                verdict=json.loads(_canon(verdict)),
                created_at=datetime.now(UTC).isoformat(timespec="seconds"))
    npy = d / f"{tid}.npy"
    if not npy.exists():
        tmp = d / f"{tid}.{os.getpid()}.tmp.npy"
        np.save(tmp, np.asarray(excess, dtype=float))
        os.replace(tmp, npy)
    try:
        with open(js, "x", encoding="utf-8") as fh:
            json.dump(rec.to_json(), fh, indent=1, sort_keys=True, default=str)
    except FileExistsError:
        pass
    return tid


def all_trials(root: Path | str | None = None, purpose: str | None = None) -> list[Trial]:
    d = trials_dir(root)
    if not d.exists():
        return []
    out = [Trial(**json.loads(p.read_text("utf-8"))) for p in sorted(d.glob("*.json"))]
    return [t for t in out if purpose is None or t.purpose == purpose]


def count(root: Path | str | None = None, purpose: str | None = "research") -> int:
    return len(all_trials(root, purpose))


def sharpes(root: Path | str | None = None, purpose: str | None = "research") -> list[float]:
    """Annualized Sharpe of daily net excess, one per trial."""
    return [float(t.verdict["sharpe"]) for t in all_trials(root, purpose)]


def returns_matrix(ids: list[str], root: Path | str | None = None) -> np.ndarray:
    """[T, K] daily net excess of the given trials. All must share the same panel rows."""
    d = trials_dir(root)
    cols = [np.load(d / f"{tid}.npy") for tid in ids]
    if len({c.shape for c in cols}) > 1:
        raise ValueError("trials have different lengths; they were run on different panels")
    return np.column_stack(cols) if cols else np.empty((0, 0))
