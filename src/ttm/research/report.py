"""The verdict report: every research trial re-scored with the FINAL trial count.

Each verdict in the registry was deflated with the number of trials registered when it was
judged, so early trials were judged leniently. final_table() recomputes the deflated
Sharpe of every research trial from its stored daily net excess, with N = all research
trials and V = the variance of all their Sharpes, then re-applies the court's pass rule.

Day index: a trial's .npy has one value per panel row of the panel it was judged on, and
its record holds that panel's first and last day. build_panel(start, end) on the same store
gives the same rows; the length is checked against the .npy. Tests pass `days` instead.
"""
from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from ttm.research import court, registry, stats
from ttm.research.contracts import Trial

FMETF_FROM = date(2013, 12, 2)   # decision 35: real index fund from here, a proxy before
REPO = Path(__file__).resolve().parents[3]

COLUMNS = ["trial_id", "family", "name", "rebalance_every", "ann_excess", "sharpe",
           "turnover", "max_drawdown", "subperiods_positive", "holds_liquid", "lookahead_ok",
           "dsr_at_judgement", "dsr_final", "passed_final", "excess_proxy_bench",
           "excess_fmetf", "first_fail"]


def _days_for(t: Trial, n: int, root, days: Sequence[date] | None,
              cache: dict) -> np.ndarray:
    if days is None:
        key = (t.start, t.end)
        if key not in cache:
            from ttm.research.panel import build_panel
            p = build_panel(date.fromisoformat(t.start), date.fromisoformat(t.end), root=root)
            cache[key] = np.array(p.days, dtype="datetime64[D]")
        d = cache[key]
    else:
        d = np.array(list(days), dtype="datetime64[D]")
    if d.size != n:
        raise ValueError(f"trial {t.trial_id}: {n} stored returns but {d.size} panel days "
                         f"for {t.start}..{t.end}; the store changed since it was judged")
    return d


def first_fail(lookahead_ok: bool, ann_excess: float, dsr: float, subperiods: int,
               holds_liquid: bool, invested: bool = True) -> str | None:
    """The first reason the court's pass rule fails, in plain words; None if it passes."""
    if not invested:
        return "never traded (its inputs had no data)"
    if not lookahead_ok:
        return "peeks at the future (look-ahead test failed)"
    if not ann_excess > 0:
        return "lost to the index fund after costs"
    if dsr < court.DSR_LEVEL:
        return "could be luck (score after luck correction below 0.95)"
    if subperiods < court.MIN_SUBPERIODS:
        return f"won in fewer than {court.MIN_SUBPERIODS} of 4 time slices"
    if not holds_liquid:
        return "edge vanishes in the most liquid stocks"
    return None


def final_table(root=None, *, days: Sequence[date] | None = None) -> pl.DataFrame:
    """One row per research trial, re-scored with the final trial count."""
    trials = registry.all_trials(root, "research")
    d = registry.trials_dir(root)
    rets = [np.load(d / f"{t.trial_id}.npy") for t in trials]
    srs = np.array([stats.sharpe(x) for x in rets])
    n = len(trials)
    var_sr = float(srs.var(ddof=1)) if n > 1 else 0.0
    cut = np.datetime64(FMETF_FROM, "D")
    cache: dict = {}
    rows = []
    for t, x, sr in zip(trials, rets, srs, strict=True):
        v = t.verdict
        dsr = stats.deflated_sharpe(x, n, var_sr)
        day = _days_for(t, x.size, root, days, cache)
        early, late = x[day < cut], x[day >= cut]
        why = first_fail(bool(v["lookahead_ok"]), float(v["ann_excess"]), dsr,
                         int(v["subperiods_positive"]), bool(v["holds_liquid"]),
                         bool(np.isfinite(x).any()))
        rows.append({
            "trial_id": t.trial_id, "family": t.family, "name": t.name,
            "rebalance_every": int(t.spec["rebalance_every"]),
            "ann_excess": float(v["ann_excess"]), "sharpe": float(sr),
            "turnover": float(v["turnover"]), "max_drawdown": float(v["max_drawdown"]),
            "subperiods_positive": int(v["subperiods_positive"]),
            "holds_liquid": bool(v["holds_liquid"]), "lookahead_ok": bool(v["lookahead_ok"]),
            "dsr_at_judgement": float(v["deflated_sharpe_p"]), "dsr_final": dsr,
            "passed_final": why is None,
            "excess_proxy_bench": (stats.ann_mean(early) if np.isfinite(early).any()
                                   else None),
            "excess_fmetf": stats.ann_mean(late) if np.isfinite(late).any() else None,
            "first_fail": why,
        })
    schema = {"trial_id": pl.Utf8, "family": pl.Utf8, "name": pl.Utf8,
              "rebalance_every": pl.Int64, "ann_excess": pl.Float64, "sharpe": pl.Float64,
              "turnover": pl.Float64, "max_drawdown": pl.Float64,
              "subperiods_positive": pl.Int64, "holds_liquid": pl.Boolean,
              "lookahead_ok": pl.Boolean, "dsr_at_judgement": pl.Float64,
              "dsr_final": pl.Float64, "passed_final": pl.Boolean,
              "excess_proxy_bench": pl.Float64, "excess_fmetf": pl.Float64,
              "first_fail": pl.Utf8}
    return pl.DataFrame(rows, schema=schema, orient="row")


def _pbo(ids: list[str], root) -> float | None:
    """CSCV PBO over trials that were ever invested; None when it cannot be computed."""
    d = registry.trials_dir(root)
    keep = [i for i in ids if np.isfinite(np.load(d / f"{i}.npy")).any()]
    try:
        return court.search_pbo(keep, root=root)
    except ValueError:
        return None


def search_summary(root=None, *, days: Sequence[date] | None = None,
                   table: pl.DataFrame | None = None) -> dict:
    df = final_table(root, days=days) if table is None else table
    ids = df["trial_id"].to_list()
    by_fam = {f: g for (f,), g in df.group_by("family", maintain_order=True)}
    passed = int(df["passed_final"].sum()) if df.height else 0
    pbo = _pbo(ids, root) if len(ids) >= 2 else None
    return {
        "trials": df.height,
        "passed_final": passed,
        "pbo": pbo,
        # PRD pass rule: a search whose PBO is 0.5 or more (or unknown) has no survivors.
        "survivors": passed if pbo is not None and pbo < 0.5 else 0,
        "best_dsr_final": float(df["dsr_final"].max()) if df.height else None,
        "per_family": {f: g.height for f, g in sorted(by_fam.items())},
        "pbo_by_family": {f: (_pbo(g["trial_id"].to_list(), root) if g.height >= 2 else None)
                          for f, g in sorted(by_fam.items())},
    }


# ---- markdown ---------------------------------------------------------------------

def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1%}"


def caveats() -> list[str]:
    """Standing caveats, each read from the file that makes it true where one exists."""
    out = [("Survivors only: the price source has no delisted companies, so every result "
           "here is flattered by leaving out the firms that failed.")]
    lots = REPO / "config" / "pse_lots.toml"
    if lots.exists() and "UNVERIFIED" in lots.read_text("utf-8").upper():
        out.append("The board-lot and tick-size table (config/pse_lots.toml) is unverified.")
    fees = REPO / "config" / "fees.toml"
    if fees.exists() and "PLACEHOLDER" in fees.read_text("utf-8"):
        out.append("Trading fees (config/fees.toml) are placeholders until a person "
                   "confirms them.")
    out.append(f"Before {FMETF_FROM:%Y-%m-%d} the index fund did not exist; results there "
               "are measured against a home-made stand-in that strays from the real fund "
               "by about 9% a year (decision 35).")
    try:
        cfg = tomllib.loads((REPO / "config" / "fees.toml").read_text("utf-8"))
        if "minimum" in cfg.get("commission", {}):
            out.append("The minimum commission per trade is ignored: the simulated book "
                       "holds fractions of shares.")
    except (FileNotFoundError, tomllib.TOMLDecodeError):
        pass
    return out


def _family_table(g: pl.DataFrame) -> list[str]:
    best = g.sort(["dsr_final", "sharpe"], descending=True).row(0, named=True)
    lines = [
        "| | |", "|---|---|",
        f"| Versions tried (variant x rebalance) | {g.height} |",
        (f"| Best variant | {best['name']} (rebalance every {best['rebalance_every']} "
        f"trading day{'s' if best['rebalance_every'] != 1 else ''}) |"),
        f"| Net gain over the index fund, per year | {_pct(best['ann_excess'])} |",
        f"| Same, 2011 to Nov 2013 (stand-in benchmark) | {_pct(best['excess_proxy_bench'])} |",
        f"| Same, Dec 2013 to 2022 (real index fund) | {_pct(best['excess_fmetf'])} |",
        f"| Score after correcting for luck (0 to 1, pass at 0.95) | {best['dsr_final']:.2f} |",
        f"| Verdict | {'PASS' if best['passed_final'] else 'FAIL: ' + best['first_fail']} |",
    ]
    return lines


def render(root=None, *, days: Sequence[date] | None = None) -> str:
    df = final_table(root, days=days)
    s = search_summary(root, days=days, table=df)
    n, k = s["trials"], s["survivors"]
    singles = df.filter(pl.col("family") != "combo")
    combos = df.filter(pl.col("family") == "combo")
    fams = sorted(singles["family"].unique().to_list())
    vetoed = s["passed_final"] > 0 and k == 0
    head = (f"{k} of {n} tested strategy ideas survived the court." if k
            else f"Nothing passed: 0 of {n} tested strategy ideas survived the court"
                 + (f" ({s['passed_final']} passed one by one, but the search as a whole"
                    " failed the overfitting test)." if vetoed else "."))
    L = [head, "", "# Factory verdict 1", "",
         "## What was searched", "",
         (f"We tested {n} versions of {len(fams)} kinds of stock-picking idea on Philippine "
         "Stock Exchange history from 2011 to 2022, plus pairs of ideas blended together "
         f"({combos.height} pairs). Each version buys the top fifth of stocks by its score, "
         "pays realistic trading costs, and is compared with simply holding the index fund. "
         "The list of versions was fixed before any result was seen. Data from 2023 on was "
         "kept sealed and not used."), "",
         ("Testing many ideas makes some look good by luck. Every score below is corrected "
         f"for all {n} tries, not just the one shown."), "",
         "## Result", "",
         f"- Ideas tested: {n}",
         f"- Survived: {k}",
         f"- Best score after correcting for luck: {_pct_or(s['best_dsr_final'])}",
         (f"- Search-level overfitting risk (PBO): {_num(s['pbo'])}. This is the chance that "
         "the version which looked best in one half of history does worse than the typical "
         "version in the other half; 0.5 or more means the ranking is mostly luck."), ""]
    if k:
        L += ["### Survivors", "", "| Idea | Rebalance (days) | Net gain per year | Score |",
              "|---|---|---|---|"]
        for r in df.filter(pl.col("passed_final")).sort("dsr_final", descending=True
                                                       ).iter_rows(named=True):
            L.append(f"| {r['name']} | {r['rebalance_every']} | {_pct(r['ann_excess'])} | "
                     f"{r['dsr_final']:.2f} |")
        L.append("")
    L += ["## Each kind of idea", ""]
    for f in fams:
        g = singles.filter(pl.col("family") == f)
        pbo_f = s["pbo_by_family"].get(f)
        L += [f"### {f}", ""] + _family_table(g)
        if pbo_f is not None:
            L.append(f"| Overfitting risk within this kind (PBO) | {pbo_f:.2f} |")
        L.append("")
    L += ["## Blended pairs", ""]
    cp = combos.filter(pl.col("passed_final"))
    if combos.height == 0:
        L += ["No pairs were tested.", ""]
    elif cp.height == 0:
        best = combos.sort("dsr_final", descending=True).row(0, named=True)
        L += [(f"None of the {combos.height} pairs passed. The best was {best['name']} "
              f"({_pct(best['ann_excess'])} a year, score {best['dsr_final']:.2f})."), ""]
    else:
        L += ["| Pair | Net gain per year | Score |", "|---|---|---|"]
        for r in cp.sort("dsr_final", descending=True).iter_rows(named=True):
            L.append(f"| {r['name']} | {_pct(r['ann_excess'])} | {r['dsr_final']:.2f} |")
        L.append("")
    early = df["excess_proxy_bench"].drop_nulls()
    late = df["excess_fmetf"].drop_nulls()
    L += ["## Early years versus later years", "",
          ("Before December 2013 there was no index fund to compare with, so a stand-in was "
          "used. The two periods are shown apart."), "",
          "| | 2011 to Nov 2013 (stand-in) | Dec 2013 to 2022 (index fund) |", "|---|---|---|",
          (f"| Median net gain per year, all versions | {_pct(_med(early))} | "
          f"{_pct(_med(late))} |"),
          (f"| Versions ahead of the benchmark | {int((early > 0).sum())} of {early.len()} | "
          f"{int((late > 0).sum())} of {late.len()} |"), "",
          "## Standing caveats", ""]
    L += [f"- {c}" for c in caveats()]
    L.append("")
    text = "\n".join(L)
    return text.replace("—", ",").replace("–", "-")


def _med(s: pl.Series) -> float | None:
    return float(s.median()) if s.len() else None


def _num(x) -> str:
    return "not computable" if x is None else f"{x:.2f}"


def _pct_or(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


DEFAULT_REPORT = "docs/factory-verdict-1.md"


def write_markdown(path=DEFAULT_REPORT, root=None, *,
                   days: Sequence[date] | None = None) -> Path:
    p = REPO / DEFAULT_REPORT if path == DEFAULT_REPORT else Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = render(root, days=days)
    notes = REPO / "docs" / "factory-notes.md"  # the planner's hand-written reading, kept
    if notes.exists() and "## Each kind of idea" in text:
        i = text.index("## Each kind of idea")
        text = text[:i] + notes.read_text("utf-8").rstrip() + "\n\n" + text[i:]
    p.write_text(text, encoding="utf-8")
    return p


def export_trials(root=None, dest=None) -> int:
    """Copy every trial record (JSON only, verdicts, no prices or returns) to research/trials/
    so the portal can show research where the data store is absent. Returns the count."""
    import shutil

    from ttm.research import registry
    dest = Path(dest) if dest is not None else REPO / "research" / "trials"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(registry.trials_dir(root).glob("*.json")):
        shutil.copyfile(f, dest / f.name)
        n += 1
    return n
