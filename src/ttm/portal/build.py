"""Build the static portal (PRD section 6, decision S1) from repo files.

Inputs (all optional; a missing input renders as an honest empty state):
  control/factory.toml          pause, book, safety limits, vault
  control/ideas/*.md            front matter + plain-words body (README.md is skipped)
  <data root>/trials/*.json     one Trial.to_json() each, verdict = Verdict fields
  ledger/*.json                 one entry per trading day, hash-chained

Ledger hash rule (the ledger lane must write it the same way):
  hash = sha256(canonical(entry without "hash")).hexdigest(), where canonical is
  json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) in UTF-8.
  The first entry's prev_hash is "" or 64 zeros; every later prev_hash is the previous hash.

The page never shows raw PSE prices: order values (est_value) are dropped here, before the
data reaches the page, because value / shares would give the price back.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

TEMPLATE = Path(__file__).with_name("template.html")
# Portal buttons open issue forms here (decision 41, .github/ISSUE_TEMPLATE/).
REPO_URL = "https://github.com/AllMites/to-the-moon"
GENESIS = "0" * 64
TRAILING_DAYS = 126  # about 6 months of trading days, for the shortfall-vs-index limit

# Why a trial failed, in the order the pass rule checks it. key -> (label, plain gloss).
REASONS = {
    "lookahead": ("Peeked at the future", "used data it could not have had that day"),
    "luck": ("Could be luck", "score after correcting for luck was too low"),
    "overfit": ("Search fooled itself", "chance the search fooled itself was 50% or more"),
    "unstable": ("Only some years", "beat the index fund in fewer than 3 of 4 time slices"),
    "illiquid": ("Thin stocks only", "edge vanished in big, easy-to-trade stocks"),
}


# ---------------------------------------------------------------- ledger chain

def canonical(entry: dict) -> bytes:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def entry_hash(entry: dict) -> str:
    return hashlib.sha256(canonical(entry)).hexdigest()


@dataclass
class ChainReport:
    ok: bool
    n: int
    broken_at: str | None = None   # day of the first bad entry
    reason: str = ""
    per_day: list[bool] = field(default_factory=list)


def verify_chain(entries: list[dict]) -> ChainReport:
    """Check every hash and every link. Entries must be in day order (file name order)."""
    per: list[bool] = []
    first_bad: tuple[str, str] | None = None
    prev_hash, prev_day = None, None
    for e in entries:
        day = str(e.get("day", "?"))
        problem = ""
        if e.get("hash") != entry_hash(e):
            problem = "its contents do not match its fingerprint (hash)"
        elif prev_hash is None and e.get("prev_hash") not in ("", GENESIS):
            problem = "the first day points at a missing earlier day"
        elif prev_hash is not None and e.get("prev_hash") != prev_hash:
            problem = "it does not point at the day before it"
        elif prev_day is not None and day <= prev_day:
            problem = "days are out of order"
        per.append(not problem)
        if problem and first_bad is None:
            first_bad = (day, problem)
        prev_hash, prev_day = e.get("hash"), day
    if first_bad:
        return ChainReport(False, len(entries), first_bad[0], first_bad[1], per)
    return ChainReport(True, len(entries), per_day=per)


# ---------------------------------------------------------------- readers

def _read_json_dir(d: Path) -> list[dict]:
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue  # an unreadable file is skipped; the chain check still sees the gap
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _scalar(raw: str):
    v = raw.strip()
    if v.startswith("[") and v.endswith("]"):
        return [_scalar(x) for x in v[1:-1].split(",") if x.strip()]
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    return v or None


def parse_idea(text: str) -> tuple[dict, str]:
    """Tiny front-matter reader for the idea template (key: value, inline lists)."""
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()
    meta: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return meta, "\n".join(lines[i + 1:]).strip()
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        key, raw = line.split(":", 1)
        hash_at = raw.find(" #")
        if hash_at >= 0:
            raw = raw[:hash_at]
        meta[key.strip()] = _scalar(raw)
    return {}, text.strip()


def read_ideas(d: Path) -> list[dict]:
    if not d.is_dir():
        return []
    ideas = []
    for p in sorted(d.glob("*.md")):
        if p.name.lower() == "readme.md":
            continue
        meta, body = parse_idea(p.read_text(encoding="utf-8"))
        trials = meta.get("trials") or []
        ideas.append({
            "file": p.name,
            "title": meta.get("title") or p.stem,
            "from": meta.get("from") or "",
            "status": (meta.get("status") or "proposed").lower(),
            "family": meta.get("family") or "",
            "trials": trials if isinstance(trials, list) else [trials],
            "body": body,
        })
    return ideas


def read_factory(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open("rb") as f:
        return tomllib.load(f)


# ---------------------------------------------------------------- model

def fail_reasons(v: dict) -> list[str]:
    out = []
    if not v.get("lookahead_ok", True):
        out.append("lookahead")
    if (v.get("deflated_sharpe_p") or 0) < 0.95:
        out.append("luck")
    if v.get("pbo") is not None and v["pbo"] >= 0.5:
        out.append("overfit")
    if (v.get("subperiods_positive") or 0) < 3:
        out.append("unstable")
    if not v.get("holds_liquid", False):
        out.append("illiquid")
    return out


def _trial_view(t: dict) -> dict:
    v = t.get("verdict") or {}
    passed = bool(v.get("passed"))
    return {
        "id": t.get("trial_id", ""), "family": t.get("family", "?"), "name": t.get("name", "?"),
        "params": t.get("params") or {}, "purpose": t.get("purpose", ""),
        "idea": Path(t["idea"]).name if t.get("idea") else None,
        "created_at": t.get("created_at", ""), "v": v, "passed": passed,
        "reasons": [] if passed else (fail_reasons(v) or ["other"]),
    }


def _ledger_view(entries: list[dict]) -> list[dict]:
    out = []
    for e in entries:
        orders = [{k: o.get(k) for k in ("symbol", "side", "shares")} for o in e.get("orders") or []]
        positions = [{k: p.get(k) for k in ("symbol", "weight", "shares")}
                     for p in e.get("positions") or []]
        out.append({
            "day": e.get("day"), "status": e.get("status", "ok"), "hash": e.get("hash", ""),
            "prev_hash": e.get("prev_hash", ""), "book": e.get("book") or [],
            "equity": e.get("equity"), "bench_equity": e.get("bench_equity"),
            "positions": positions, "orders": orders, "note": e.get("note") or "",
        })
    return out


def _safety(factory: dict | None, ledger: list[dict]) -> dict:
    s = (factory or {}).get("safety", {})
    eq = [e["equity"] for e in ledger if isinstance(e.get("equity"), (int, float))]
    be = [e["bench_equity"] for e in ledger if isinstance(e.get("bench_equity"), (int, float))]
    drawdown = None
    if eq:
        peak, worst, cur = eq[0], 0.0, 0.0
        for x in eq:
            peak = max(peak, x)
            cur = x / peak - 1
            worst = min(worst, cur)
        drawdown = {"now": -cur, "worst": -worst}
    gap = None
    if len(eq) >= 2 and len(be) == len(eq):
        k = min(TRAILING_DAYS, len(eq) - 1)
        book_r = eq[-1] / eq[-1 - k] - 1
        bench_r = be[-1] / be[-1 - k] - 1
        gap = {"shortfall": max(0.0, bench_r - book_r), "days": k, "full": k >= TRAILING_DAYS}
    max_w = None
    if ledger and ledger[-1]["positions"]:
        max_w = max((p.get("weight") or 0) for p in ledger[-1]["positions"])
    return {
        "max_drawdown": s.get("max_drawdown"), "max_gap": s.get("max_gap_vs_benchmark"),
        "kill": bool(s.get("kill", False)), "drawdown": drawdown, "gap": gap,
        "max_weight_limit": (factory or {}).get("portfolio", {}).get("max_weight"),
        "max_weight_now": max_w,
    }


def build_model(control_dir: Path, trials_dir: Path, ledger_dir: Path, source: str) -> dict:
    factory = read_factory(control_dir / "factory.toml")
    ideas = read_ideas(control_dir / "ideas")
    trials = [_trial_view(t) for t in _read_json_dir(trials_dir)]
    raw_ledger = sorted(_read_json_dir(ledger_dir), key=lambda e: str(e.get("day", "")))
    chain = verify_chain(raw_ledger)
    ledger = _ledger_view(raw_ledger)

    fam: dict[str, dict] = {}
    for t in trials:
        f = fam.setdefault(t["family"], {"family": t["family"], "passed": 0, "failed": 0})
        f["passed" if t["passed"] else "failed"] += 1
    families = sorted(fam.values(), key=lambda f: (-(f["passed"] + f["failed"]), f["family"]))
    counts = {k: 0 for k in [*REASONS, "other"]}
    for t in trials:
        for r in t["reasons"]:
            counts[r] += 1
    reasons = [{"key": k, "label": REASONS[k][0], "gloss": REASONS[k][1], "count": counts[k]}
               for k in REASONS]
    if counts["other"]:
        reasons.append({"key": "other", "label": "Other", "gloss": "failed for another reason",
                        "count": counts["other"]})

    by_id = {t["id"]: t for t in trials}
    in_book = list(((factory or {}).get("book") or {}).get("strategies") or [])
    fams_in_book = {by_id[i]["family"] for i in in_book if i in by_id}
    book = []
    for tid in in_book:
        t = by_id.get(tid)
        n_same = sum(1 for i in in_book if i in by_id and t and by_id[i]["family"] == t["family"])
        share = (1 / len(fams_in_book) / n_same) if t and fams_in_book else None
        book.append({"trial_id": tid, "found": t is not None, "share": share,
                     **({k: t[k] for k in ("name", "family", "passed", "v")} if t else {})})
    ledger_book = ledger[-1]["book"] if ledger else []

    return {
        "source": source,
        "repo_url": REPO_URL,
        "built_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "factory": factory,
        "ideas": ideas,
        "trials": trials,
        "families": families,
        "reasons": reasons,
        "ledger": ledger,
        "chain": asdict(chain),
        "book": {"strategies": book, "ledger_book": ledger_book,
                 "mismatch": bool(ledger) and sorted(ledger_book) != sorted(in_book)},
        "safety": _safety(factory, ledger),
    }


def render(model: dict) -> str:
    data = json.dumps(model, ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</", "<\\/").replace("<!--", "<\\!--")
    n_pass = sum(1 for t in model["trials"] if t["passed"])
    summary = html.escape(
        f"Built {model['built_at']} from {model['source']}: {len(model['trials'])} trials "
        f"({n_pass} passed), {len(model['ledger'])} ledger days, {len(model['ideas'])} ideas. "
        f"Ledger chain {'intact' if model['chain']['ok'] else 'BROKEN'}."
    )
    page = TEMPLATE.read_text(encoding="utf-8")
    return page.replace("__SUMMARY__", summary).replace("/*__DATA__*/null", data)


def default_paths(repo: Path, fixture: bool) -> tuple[Path, Path, Path]:
    if fixture:
        base = repo / "portal" / "fixture"
        return base / "control", base / "trials", base / "ledger"
    data_root = Path(os.environ.get("TTM_DATA_DIR", repo / "data"))
    trials = data_root / "trials"
    if not any(trials.glob("*.json")):
        # No local registry (Joseph's copy, the GitHub job): use the committed export.
        trials = repo / "research" / "trials"
    return repo / "control", trials, repo / "ledger"


def build(out: Path, control_dir: Path, trials_dir: Path, ledger_dir: Path, source: str) -> dict:
    model = build_model(control_dir, trials_dir, ledger_dir, source)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(model), encoding="utf-8", newline="\n")
    return model
