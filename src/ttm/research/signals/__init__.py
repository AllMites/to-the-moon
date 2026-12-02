"""Signal library. Every module here with a `grid()` function is searched.

all_signals() discovers them; resolve() rebuilds a signal from a trial record.
Combo is the only signal defined here: a rank average of other signals.
"""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass

import numpy as np

from ttm.research.contracts import Panel, Signal


def all_signals() -> dict[str, Signal]:
    """name -> signal, for every variant in every module's grid(). Names must be unique."""
    out: dict[str, Signal] = {}
    for m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        mod = importlib.import_module(f"{__name__}.{m.name}")
        for s in getattr(mod, "grid", list)():
            if s.name in out:
                raise ValueError(f"duplicate signal name {s.name!r}")
            out[s.name] = s
    return out


def canonical() -> dict[str, Signal]:
    """family -> its first grid variant. Fixed before any result is seen; combos use these."""
    out: dict[str, Signal] = {}
    for s in all_signals().values():
        out.setdefault(s.family, s)
    return out


def _rank_pct(x: np.ndarray) -> np.ndarray:
    """Cross-sectional rank in (0, 1] per row; NaN stays NaN."""
    order = np.argsort(np.argsort(np.where(np.isnan(x), np.inf, x), axis=1), axis=1) + 1.0
    n = np.sum(~np.isnan(x), axis=1, keepdims=True)
    return np.where(np.isnan(x), np.nan, order / np.maximum(n, 1))


@dataclass(frozen=True)
class Combo:
    """Mean of the parts' cross-sectional ranks. A name needs a view from every part."""
    parts: tuple[Signal, ...]
    family = "combo"

    @property
    def name(self) -> str:
        return "combo(" + "+".join(sorted(p.name for p in self.parts)) + ")"

    def params(self) -> dict:
        return {"parts": sorted(p.name for p in self.parts)}

    def scores(self, panel: Panel) -> np.ndarray:
        return np.mean([_rank_pct(p.scores(panel)) for p in self.parts], axis=0)


def resolve(family: str, name: str, params: dict) -> Signal:
    """The signal a trial record describes."""
    sigs = all_signals()
    if family == "combo":
        return Combo(tuple(sigs[n] for n in params["parts"]))
    return sigs[name]
