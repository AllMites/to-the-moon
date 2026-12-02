"""Write the portal fixture to portal/fixture/ (python -m ttm.portal.fixture).

Made-up but believable: 60 trials in 8 families (4 passed), 40 ledger days with a valid hash
chain (one gap day, one paused day), 6 ideas in mixed states. No real prices anywhere.
Deterministic, so rerunning it gives the same files.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from datetime import date, timedelta
from pathlib import Path

from ttm.portal.build import GENESIS, entry_hash

FAMILIES = {  # family -> (n trials, n passed, param grid)
    "momentum": (12, 2, [("lookback", [63, 126, 252]), ("skip", [0, 21]), ("rebal", [21, 63])]),
    "reversal": (9, 0, [("lookback", [5, 10, 21]), ("rebal", [5, 21, 63])]),
    "low_vol": (8, 1, [("window", [63, 126, 252, 504]), ("rebal", [21, 63])]),
    "high_52w": (7, 0, [("near", [0.85, 0.9, 0.95, 0.98]), ("rebal", [21, 63])]),
    "illiquidity": (7, 0, [("window", [21, 63, 126, 252]), ("rebal", [21, 63])]),
    "lottery": (6, 0, [("max_days", [5, 10, 21]), ("rebal", [21, 63])]),
    "calendar": (6, 0, [("event", ["turn_of_month", "pre_holiday", "payday"]),
                        ("hold", [3, 5])]),
    "dividend": (5, 1, [("yield_rank", [0.2, 0.3]), ("pre_ex_days", [5, 10, 21])]),
}
SYMBOLS = [("SM", 10), ("BDO", 10), ("ALI", 100), ("ICT", 10), ("JFC", 10), ("AC", 10),
           ("MER", 10), ("TEL", 5), ("URC", 10), ("GLO", 5), ("CNVRG", 100), ("MONDE", 100)]

IDEAS = [
    ("2026-10-20-winners-keep-winning.md", "Stocks that rose most this year keep rising",
     "agent", "passed", "momentum",
     ("Names with the best 12-month return, skipping the last month, beat the index fund "
     "over the next month.\n\nWhy it might be true: investors react slowly to good news. "
     "Why it might not: on a small exchange the winners are few and costly to trade.")),
    ("2026-10-22-cheap-lottery-stocks.md", "Avoid stocks that jump like lottery tickets",
     "joseph", "dead", "lottery",
     ("Stocks with one huge daily jump last month do worse next month, so skipping them "
     "should help.\n\nWhy it might be true: people overpay for a long shot. Why it might "
     "not: on the PSE these are mostly thin names we cannot trade anyway.")),
    ("2026-11-02-buybacks-go-up.md", "Companies that buy back shares go up",
     "joseph", "proposed", "",
     ("When a company announces it is buying back its own shares, the stock beats the index "
     "fund over the next three months.\n\nWhy it might be true: the company thinks it is "
     "cheap and is putting money behind it. Why it might not: the news is priced in the "
     "same day.")),
    ("2026-11-05-payday-effect.md", "Stocks rise around payday",
     "joseph", "approved", "calendar",
     ("The index rises in the days around the 15th and the 30th, when salaries land.\n\n"
     "Why it might be true: new savings get invested on payday. Why it might not: the "
     "effect is too small to beat a 1.2% round trip.")),
    ("2026-11-08-dividend-before-ex-date.md", "Buy high-dividend stocks before the ex-date",
     "daniel", "running", "dividend",
     ("High-yield names drift up in the two weeks before their ex-dividend date.\n\n"
     "Why it might be true: income buyers crowd in late. Why it might not: the drop on the "
     "ex-date eats the drift.")),
    ("2026-11-20-oil-leads-miners.md", "Oil price moves lead local energy stocks",
     "agent", "proposed", "",
     ("A big week for oil is followed by a good week for local energy and mining names.\n\n"
     "Why it might be true: local prices update slowly to world news. Why it might not: "
     "the link is weak and the names are few.")),
]
IDEA_FOR = {"momentum": IDEAS[0][0], "lottery": IDEAS[1][0], "dividend": IDEAS[4][0]}


def _verdict(rng: random.Random, passed: bool, pbo: float | None) -> dict:
    if passed:
        sharpe = rng.uniform(0.75, 1.1)
        return {"n_days": 3330, "ann_ret": rng.uniform(0.09, 0.14),
                "ann_excess": rng.uniform(0.04, 0.07), "sharpe": sharpe,
                "max_drawdown": rng.uniform(0.18, 0.27), "turnover": rng.uniform(1.5, 4.0),
                "deflated_sharpe_p": rng.uniform(0.955, 0.99), "pbo": pbo,
                "subperiods_positive": rng.choice([3, 4]), "holds_liquid": True,
                "lookahead_ok": True, "passed": True}
    v = {"n_days": 3330, "ann_ret": rng.uniform(-0.04, 0.09),
         "ann_excess": rng.uniform(-0.06, 0.035), "sharpe": rng.uniform(-0.4, 0.7),
         "max_drawdown": rng.uniform(0.2, 0.55), "turnover": rng.uniform(1.0, 14.0),
         "deflated_sharpe_p": rng.uniform(0.05, 0.94), "pbo": pbo,
         "subperiods_positive": rng.choice([0, 1, 2, 2, 3, 3]),
         "holds_liquid": rng.random() < 0.4, "lookahead_ok": rng.random() > 0.04,
         "passed": False}
    return v


def _trials(rng: random.Random) -> list[dict]:
    out = []
    t0 = date(2026, 11, 10)
    for fam, (n, n_pass, grid) in FAMILIES.items():
        pbo = None if fam == "calendar" else round(rng.uniform(0.18, 0.62), 3)
        combos = [{}]
        for key, vals in grid:
            combos = [{**c, key: v} for c in combos for v in vals]
        rng.shuffle(combos)
        for i, params in enumerate(combos[:n]):
            name = fam + "_" + "_".join(str(v) for v in params.values())
            spec = {"top_frac": 0.2, "min_names": 5, "rebalance_every": 21,
                    "min_med_value": 1_000_000, "max_weight": 0.15, "capital": 500_000,
                    "max_adv_frac": 0.05}
            tid = hashlib.sha1(json.dumps([fam, name, params, spec, "2009-08-03", "2022-12-30"],
                                          sort_keys=True).encode()).hexdigest()
            passed = i < n_pass
            day = t0 + timedelta(days=rng.randint(0, 22))
            out.append({
                "trial_id": tid, "family": fam, "name": name, "params": params, "spec": spec,
                "start": "2009-08-03", "end": "2022-12-30", "purpose": "research",
                "idea": f"control/ideas/{IDEA_FOR[fam]}" if fam in IDEA_FOR else None,
                "verdict": _verdict(rng, passed, pbo if not passed or pbo is None or pbo < 0.5
                                    else 0.34),
                "created_at": f"{day.isoformat()}T{rng.randint(10, 22):02d}:{rng.randint(0, 59):02d}:00Z",
            })
    return out


def _days(end: date, n: int) -> list[date]:
    days, d = [], end
    holidays = {date(2026, 11, 30)}
    while len(days) < n:
        if d.weekday() < 5 and d not in holidays:
            days.append(d)
        d -= timedelta(days=1)
    return days[::-1]


def _ledger(rng: random.Random, book: list[str]) -> list[dict]:
    days = _days(date(2026, 12, 2), 40)
    held = rng.sample(SYMBOLS, 9)
    weights = [rng.uniform(0.07, 0.15) for _ in held]
    scale = 0.96 / sum(weights)
    weights = [min(0.15, w * scale) for w in weights]
    shares = {s: max(lot, round(rng.uniform(3, 60)) * lot) for s, lot in held}
    eq, be, prev, out = 1.0, 1.0, GENESIS, []
    for i, d in enumerate(days):
        status, note = "ok", ""
        if i == 17:
            status, note = "gap", "Run missed (data source timed out). Backfilled the next day."
        if i == 26:
            status, note = "paused", "Paused by Daniel for a data check. No trades."
        if status == "ok":
            b = rng.gauss(0.0003, 0.009)
            eq *= 1 + b + rng.gauss(0.0006, 0.004)
            be *= 1 + b
        orders = []
        if i == len(days) - 1:  # tomorrow is a rebalance day
            for (s, lot), side in zip(held[:4], ["buy", "sell", "buy", "sell"]):
                k = round(rng.uniform(1, 8)) * lot
                orders.append({"symbol": s, "side": side, "shares": k,
                               "est_value": float(k * rng.randint(20, 900))})
        positions = [{"symbol": s, "weight": round(w * (1 + rng.gauss(0, 0.03)), 4),
                      "shares": shares[s]} for (s, _), w in zip(held, weights)]
        e = {"day": d.isoformat(), "status": status, "prev_hash": prev,
             "book": list(book), "equity": round(eq, 6), "bench_equity": round(be, 6),
             "positions": positions, "orders": orders, "note": note}
        e["hash"] = entry_hash(e)
        prev = e["hash"]
        out.append(e)
    return out


FACTORY = """# Fixture control file (same shape as control/factory.toml). Not real.

[run]
paused = false

[portfolio]
capital_php = 500000
min_med_value = 1000000
max_adv_frac = 0.05
max_weight = 0.15
rebalance_every = 21

[book]
strategies = [{book}]

[safety]
kill = false
max_drawdown = 0.25
max_gap_vs_benchmark = 0.15

[vault]
opened = false
"""


def write(base: Path) -> None:
    rng = random.Random(7)
    if base.exists():
        shutil.rmtree(base)
    for sub in ("control/ideas", "trials", "ledger"):
        (base / sub).mkdir(parents=True)
    trials = _trials(rng)
    passed = [t for t in trials if t["verdict"]["passed"]]
    book = [passed[0]["trial_id"], next(t for t in passed if t["family"] == "low_vol")["trial_id"]]
    by_fam: dict[str, list[str]] = {}
    for t in trials:
        by_fam.setdefault(t["family"], []).append(t["trial_id"])
    for t in trials:
        (base / "trials" / f"{t['trial_id']}.json").write_text(
            json.dumps(t, indent=1), encoding="utf-8", newline="\n")
    for e in _ledger(rng, book):
        (base / "ledger" / f"{e['day']}.json").write_text(
            json.dumps(e, indent=1), encoding="utf-8", newline="\n")
    (base / "control" / "factory.toml").write_text(
        FACTORY.replace("{book}", ", ".join(f'"{b}"' for b in book)), encoding="utf-8",
        newline="\n")
    for fname, title, who, status, fam, body in IDEAS:
        ids = by_fam.get(fam, []) if status in ("running", "passed", "dead") else []
        if status == "running":
            ids = ids[:3]
        front = (f"---\ntitle: {title}\nfrom: {who}\nstatus: {status}\nfamily: {fam}\n"
                 f"trials: [{', '.join(ids)}]\n---\n")
        (base / "control" / "ideas" / fname).write_text(front + body + "\n", encoding="utf-8",
                                                         newline="\n")


if __name__ == "__main__":
    write(Path("portal/fixture"))
    print("wrote portal/fixture/")
