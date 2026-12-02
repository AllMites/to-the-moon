"""python -m ttm.portal [--fixture] [--out portal/index.html]

Rebuilds the static six-screen portal from repo files. --fixture reads portal/fixture/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ttm.portal.build import build, default_paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ttm.portal", description=__doc__)
    ap.add_argument("--fixture", action="store_true", help="read portal/fixture/ instead")
    ap.add_argument("--out", default="portal/index.html")
    ap.add_argument("--repo", default=".", help="repo root (default: current directory)")
    ap.add_argument("--control", help="override control dir")
    ap.add_argument("--trials", help="override trials dir (default <data root>/trials)")
    ap.add_argument("--ledger", help="override ledger dir")
    a = ap.parse_args(argv)
    control, trials, ledger = default_paths(Path(a.repo), a.fixture)
    control = Path(a.control) if a.control else control
    trials = Path(a.trials) if a.trials else trials
    ledger = Path(a.ledger) if a.ledger else ledger
    m = build(Path(a.out), control, trials, ledger, "fixture" if a.fixture else "repo files")
    chain = "intact" if m["chain"]["ok"] else f"BROKEN at {m['chain']['broken_at']}"
    print(f"wrote {a.out}: {len(m['trials'])} trials, {len(m['ledger'])} ledger days, "
          f"{len(m['ideas'])} ideas, chain {chain}")


if __name__ == "__main__":
    main()
