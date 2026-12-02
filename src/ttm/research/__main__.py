"""python -m ttm.research search [--search K] [--limit N] | report [--out PATH]"""
from __future__ import annotations

import argparse

from ttm.research import report, search


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ttm.research")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="judge the fixed search plan into the registry")
    s.add_argument("--limit", type=int, default=None, help="only the first N trials")
    s.add_argument("--search", type=int, default=1, help="which fixed plan (1 or 2)")
    r = sub.add_parser("report", help="write the verdict report with the final trial count")
    r.add_argument("--out", default=report.DEFAULT_REPORT)
    a = ap.parse_args(argv)
    if a.cmd == "search":
        search.run(limit=a.limit, search=a.search)
    else:
        print(f"wrote {report.write_markdown(a.out)}")
        print(f"exported {report.export_trials()} trial records to research/trials/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
