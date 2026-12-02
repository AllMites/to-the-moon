"""Corporate actions from PSE EDGE -> `<data root>/truth/actions.parquet` (lane T1).

Schema (contracts.ACTIONS): symbol, ex_date, kind, ratio, cash, as_of, source.
- cash_div:  cash = PHP per share, ratio null.
- stock_div: ratio = extra shares per old share (20% -> 0.2), cash null.
- split:     ratio = new shares per old share (10-for-1 -> 10, 1-for-1000 -> 0.001).
             ex_date is null when EDGE does not state the effective date (it usually
             does not); ttm.truth.adjust then places it (see that module).
- rename:    ratio = 1. ex_date = as_of (EDGE gives no effective trading date).
as_of = date of the EDGE disclosure that carries the action (the one the row links to;
for an amended disclosure this is the amendment's date, which is later than the first
announcement, so as_of errs late, never early).

EDGE endpoints used (verified by real requests 2026-12-03, see docs/truth-actions.md):
- /companyDirectory/search.ax                      listed companies (cmpy_id, symbol)
- /companyPage/dividends_and_rights_list.ax        per company: cash/stock/property
  dividends with ex-date and the disclosure id. EDGE keeps about 12 months here.
- /announcements/search.ax (tmplNm, fromDate)      disclosure index: date, company, id.
  EDGE keeps about 2 years (from Dec 2024); earlier windows return 0 rows.
- /openDiscViewer.do, /downloadHtml.do             one disclosure (date, body).
Every raw response is cached under `<data root>/raw/t1/`; reruns read the cache.
At most one network request per second.

CLI: uv run python -m ttm.truth.actions [--root DIR] [--symbols A,B] [--refresh]
     [--allow-partial]
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmlmod
import re
import sys
import time
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import polars as pl

from ttm.data import store
from ttm.data.fetch import EDGE, POLITE_SLEEP, ROW, http
from ttm.research.contracts import ACTIONS, TRUTH_DIR

RAW_DIR = ("raw", "t1")
SCHEMA = {"symbol": pl.Utf8, "ex_date": pl.Date, "kind": pl.Utf8, "ratio": pl.Float64,
          "cash": pl.Float64, "as_of": pl.Date, "source": pl.Utf8}
KINDS = ("split", "stock_div", "cash_div", "rename")
FROM, TO = "01-01-2009", "12-31-2099"   # EDGE silently keeps only ~2 years anyway
FORM = "application/x-www-form-urlencoded"


# ---- cached, throttled HTTP ---------------------------------------------------

class Edge:
    """GET/POST against EDGE with a disk cache and a 1 request/second limit."""

    def __init__(self, root: Path, refresh: bool = False) -> None:
        self.dir = root.joinpath(*RAW_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh
        self.last = 0.0
        self.network = 0

    def get(self, path: str, form: dict | None = None, tag: str = "") -> str:
        body = urllib.parse.urlencode(form).encode() if form is not None else None
        key = hashlib.sha1(path.encode() + b"\0" + (body or b"")).hexdigest()[:16]
        f = self.dir / f"{re.sub(r'[^A-Za-z0-9_-]', '_', tag)[:40]}_{key}.html"
        if f.exists() and not self.refresh:
            return f.read_text(encoding="utf-8")
        wait = POLITE_SLEEP - (time.monotonic() - self.last)
        if wait > 0:
            time.sleep(wait)
        try:
            text = http(EDGE + path, body, FORM if body is not None else None)
        finally:
            self.last = time.monotonic()
            self.network += 1
        f.write_text(text, encoding="utf-8")
        return text


# ---- parsing ------------------------------------------------------------------

TR = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL)
TD = re.compile(r"<td[^>]*>(.*?)</td>", re.DOTALL)
POPUP = re.compile(r"openPopup\('([0-9a-f]+)'\)")
CMPY = re.compile(r"cmpy_id=(\d+)")
PAGES = re.compile(r"\[\s*\d+\s*/\s*(\d+)\s*\]")
DISC_DATE = re.compile(r"Disclosure Date\s*:\s*([A-Z][a-z]{2} \d{1,2}, \d{4})")
FILE_ID = re.compile(r"downloadHtml\.do\?file_id=(\d+)")
NUM = re.compile(r"\d[\d,]*\.?\d*|\.\d+")


def _text(s: str) -> str:
    return " ".join(htmlmod.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def _day(s: str) -> date | None:
    s = s.strip()
    for fmt in ("%b %d, %Y", "%b %d, %Y %I:%M %p"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def parse_dividends(page: str) -> list[dict]:
    """Rows of a company Dividends table: security, type, rate, ex/record/pay, circular."""
    out = []
    for tr in TR.findall(page):
        tds = TD.findall(tr)
        if len(tds) != 7:
            continue
        sec, typ, rate, ex, rec, pay, circ = (_text(t) for t in tds)
        m = POPUP.search(tds[6])
        out.append({"security": sec, "type": typ, "rate": rate, "ex_date": _day(ex),
                    "ex_raw": ex, "record": _day(rec), "pay": _day(pay), "circular": circ,
                    "edge_no": m.group(1) if m else None})
    return out


def parse_announcements(page: str) -> list[dict]:
    """Rows of /announcements/search.ax: cmpy_id, template, edge_no, date, circular."""
    out = []
    for tr in TR.findall(page):
        tds = TD.findall(tr)
        if len(tds) != 5:
            continue
        c, m = CMPY.search(tds[0]), POPUP.search(tds[1])
        if not (c and m):
            continue
        out.append({"cmpy_id": c.group(1), "template": _text(tds[1]), "edge_no": m.group(1),
                    "as_of": _day(_text(tds[3])), "circular": _text(tds[4])})
    return out


def n_pages(page: str) -> int:
    m = PAGES.search(page)
    return int(m.group(1)) if m else 1


FOREIGN = re.compile(r"US|\$|CAD|USD|EUR|HK|SGD|%")
PESO_NUM = re.compile(r"PH?P?\s*(\d[\d,]*\.?\d*|\.\d+)")


def parse_cash(rate: str) -> float | None:
    """'Php31.45150', 'P0.133/Share', 'COMMON AT P0.50 PER SHARE', '0.93' -> PHP/share.

    A bare number is taken as PHP (EDGE lists PHP rates that way too). None for a foreign
    currency (US$, CAD, ...) or an amount written only in words.
    """
    r = rate.upper()
    if FOREIGN.search(r):
        return None
    m = PESO_NUM.search(r) or NUM.search(r)
    if not m:
        return None
    v = float((m.group(1) if m.re is PESO_NUM else m.group()).replace(",", ""))
    return v if v > 0 else None


def parse_stock_pct(rate: str) -> float | None:
    """'20%', '0.5605577149%' -> 0.2, 0.0056. None if not a percentage."""
    if "%" not in rate:
        return None
    m = NUM.search(rate)
    return float(m.group().replace(",", "")) / 100 if m else None


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_par_change(body: str) -> tuple[float | None, str, tuple[float, float] | None]:
    """(split ratio = new shares per old, how, (old par, new par)) from a 'Change in Par
    Value' disclosure body.

    A split needs both: par ratio p = old / new and the share count ratio s = after /
    before (Issued, else Outstanding, else Listed shares) agreeing within 1%. Then the
    ratio is p. s == 1 is a par change only (capital restructuring, no split); s != p
    (shares issued or cancelled at the same time) is 'inconsistent': neither is a split
    the price can be rescaled by. No share counts: p, marked 'par'.
    """
    t = " | ".join(_text(x) for x in re.split(r"<[^>]+>", body) if _text(x))
    m = re.search(r"Previous Par Value \| [^\d|]*([\d,]*\.?\d+)[^|]* \| New Par Value \| "
                  r"[^\d|]*([\d,]*\.?\d+)", t)
    if not m or _num(m.group(2)) <= 0 or _num(m.group(1)) <= 0:
        return None, "unparsed", None
    old, new = _num(m.group(1)), _num(m.group(2))
    p = old / new
    for label in ("Issued Shares", "Outstanding Shares", "Listed Shares"):
        c = re.search(re.escape(label) + r" \| Type of Security /Stock Symbol \| Before \| "
                      r"After \| [^|]+ \| ([\d,]+)\.? \| ([\d,]+)", t)
        if c and _num(c.group(1)) > 0 and _num(c.group(2)) > 0:
            s = _num(c.group(2)) / _num(c.group(1))
            if abs(s - 1) < 1e-9:
                return None, "par_only", (old, new)
            if abs(s / p - 1) > 0.01:
                return None, "inconsistent", (old, new)
            return p, label, (old, new)
    return p, "par", (old, new)


# ---- report -------------------------------------------------------------------

@dataclass
class ActionsReport:
    """Outcome of a run. `failed` = (symbol or step, error); `skipped` = (symbol, why, raw)."""
    ok: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    skipped: list[tuple[str, str, str]] = field(default_factory=list)
    kinds: Counter = field(default_factory=Counter)
    requests: int = 0
    path: Path | None = None

    def summary(self) -> str:
        lines = [(f"companies ok {len(self.ok)}, FAILED {len(self.failed)}; "
                 f"network requests {self.requests}; wrote {self.path}"),
                 "actions: " + ", ".join(f"{k} {self.kinds.get(k, 0)}" for k in KINDS)]
        why = Counter(w for _, w, _ in self.skipped)
        if why:
            lines.append("skipped rows: " + ", ".join(f"{k} {v}" for k, v in why.items()))
        for s, e in self.failed:
            lines.append(f"FAILED {s}: {e}")
        return "\n".join(lines)


# ---- fetch --------------------------------------------------------------------

def directory(edge: Edge) -> list[dict]:
    """Active EDGE companies: cmpy_id, security_id, name, symbol (same parse as fetch.py)."""
    out, seen, page = [], set(), 1
    while page <= 50:
        form = {"pageNo": page, "companyId": "", "keyword": "", "sortType": "",
                "dateSortType": "DESC", "cmpySortType": "ASC", "symbolSortType": "ASC",
                "sector": "ALL", "subsector": "ALL"}
        rows = [r for r in ROW.findall(edge.get("/companyDirectory/search.ax", form,
                                                f"dir_p{page}"))
                if r[3].strip() not in seen]
        if not rows:
            break
        for cmpy, sec, name, sym, _ in rows:
            seen.add(sym.strip())
            out.append({"cmpy_id": cmpy, "security_id": sec, "name": _text(name),
                        "symbol": sym.strip()})
        page += 1
    return out


def announcements(edge: Edge, tmpl: str) -> list[dict]:
    """Every disclosure EDGE still indexes whose template name contains `tmpl`."""
    form = {"companyId": "", "keyword": "", "tmplNm": tmpl, "fromDate": FROM, "toDate": TO}
    first = edge.get("/announcements/search.ax", form, f"ann_{tmpl}_p1")
    rows = parse_announcements(first)
    for p in range(2, n_pages(first) + 1):
        rows += parse_announcements(edge.get("/announcements/search.ax",
                                             {**form, "pageNo": p}, f"ann_{tmpl}_p{p}"))
    return rows


def disclosure(edge: Edge, edge_no: str, body: bool = False) -> tuple[date | None, str]:
    """(disclosure date, main document HTML if body) for one EDGE disclosure id."""
    v = edge.get(f"/openDiscViewer.do?edge_no={edge_no}", None, f"view_{edge_no}")
    m = DISC_DATE.search(v)
    d = _day(m.group(1)) if m else None
    if not body:
        return d, ""
    f = FILE_ID.search(v)
    if not f:
        raise ValueError(f"no main document in disclosure {edge_no}")
    return d, edge.get(f"/downloadHtml.do?file_id={f.group(1)}", None, f"doc_{f.group(1)}")


def _row(symbol, ex, kind, ratio, cash, as_of, source) -> dict:
    return {"symbol": symbol, "ex_date": ex, "kind": kind, "ratio": ratio, "cash": cash,
            "as_of": as_of, "source": source}


def collect(edge: Edge, symbols: list[str] | None = None,
            report: ActionsReport | None = None) -> pl.DataFrame:
    """Fetch and parse every action EDGE carries. Failures go to report.failed."""
    rep = report if report is not None else ActionsReport()
    comps = directory(edge)
    if not comps:
        raise RuntimeError("EDGE directory parse returned nothing; markup may have changed")
    by_id = {c["cmpy_id"]: c["symbol"] for c in comps}
    chosen = [c for c in comps if symbols is None or c["symbol"] in symbols]
    want = {c["symbol"] for c in chosen}
    dates: dict[str, date] = {}
    index: dict[str, list[dict]] = {}
    for tmpl in ("Dividend", "Change in Par Value", "Change in Corporate Name"):
        try:
            index[tmpl] = announcements(edge, tmpl)
        except (RuntimeError, ValueError) as e:
            rep.failed.append((f"announcements:{tmpl}", str(e)))
            index[tmpl] = []
        dates.update({a["edge_no"]: a["as_of"] for a in index[tmpl] if a["as_of"]})
    rows: list[dict] = []

    # 1. dividends, per company
    for c in chosen:
        sym = c["symbol"]
        try:
            page = edge.get("/companyPage/dividends_and_rights_list.ax"
                            "?DividendsOrRights=Dividends", {"cmpy_id": c["cmpy_id"]},
                            f"div_{sym}")
            if "Dividend Information" not in page:
                raise ValueError("dividends page has no Dividend Information table")
            for d in parse_dividends(page):
                if d["security"].upper() not in ("COMMON", sym):
                    rep.skipped.append((sym, "not_common_share", d["security"]))
                    continue
                src = f"pse_edge:dividends:{d['circular']}"
                as_of = dates.get(d["edge_no"]) if d["edge_no"] else None
                if as_of is None and d["edge_no"]:
                    as_of, _ = disclosure(edge, d["edge_no"])
                if as_of is None:
                    as_of = d["ex_date"]
                    src += ":as_of=ex_date"
                if d["ex_date"] is None:
                    rep.skipped.append((sym, "ex_date_tba", f"{d['type']} {d['rate']}"))
                    continue
                if as_of > d["ex_date"]:
                    # the linked disclosure is an amendment filed after the ex-date; a
                    # dividend cannot go ex before it is declared, so it was public by then
                    as_of = d["ex_date"]
                    src += ":as_of=ex_date"
                typ = d["type"].lower()
                if "cash" in typ:
                    cash = parse_cash(d["rate"])
                    if cash is None:
                        rep.skipped.append((sym, "cash_not_php", d["rate"]))
                        continue
                    rows.append(_row(sym, d["ex_date"], "cash_div", None, cash, as_of, src))
                elif "stock" in typ:
                    pct = parse_stock_pct(d["rate"])
                    if pct is None:
                        rep.skipped.append((sym, "stock_rate_unparsed", d["rate"]))
                        continue
                    rows.append(_row(sym, d["ex_date"], "stock_div", pct, None, as_of, src))
                else:
                    rep.skipped.append((sym, f"type_{typ}", d["rate"]))
            rep.ok.append(sym)
        except (RuntimeError, ValueError, OSError) as e:
            print(f"FAILED {sym}: {e}", file=sys.stderr)
            rep.failed.append((sym, str(e)))

    # 2. splits and reverse splits: 'Change in Par Value' (ex-date not stated by EDGE).
    # One par change = all disclosures (original + amendments) with the same old -> new
    # par. The latest one decides whether it is a split; as_of is the earliest one.
    groups: dict[tuple, list[tuple]] = {}
    for a in index["Change in Par Value"]:
        sym = by_id.get(a["cmpy_id"])
        if sym is None or sym not in want:
            continue
        try:
            d, body = disclosure(edge, a["edge_no"], body=True)
            ratio, how, pars = parse_par_change(body)
        except (RuntimeError, ValueError, OSError) as e:
            rep.failed.append((f"{sym}:par_value:{a['circular']}", str(e)))
            continue
        if pars is None:
            rep.skipped.append((sym, f"par_value_{how}", a["circular"]))
            continue
        groups.setdefault((sym, pars), []).append((a["as_of"] or d, ratio, how, a["circular"]))
    for (sym, _), items in groups.items():
        items.sort(key=lambda x: x[0])
        _, ratio, how, circ = items[-1]
        if ratio is None:
            rep.skipped.append((sym, f"par_value_{how}", circ))
            continue
        rows.append(_row(sym, None, "split", ratio, None, items[0][0],
                         f"pse_edge:par_value:{circ}:{how}"))

    # 3. renames: 'Change in Corporate Name and/or Stock Symbol'
    for a in index["Change in Corporate Name"]:
        sym = by_id.get(a["cmpy_id"])
        if sym is None or sym not in want or a["as_of"] is None:
            continue
        rows.append(_row(sym, a["as_of"], "rename", 1.0, None, a["as_of"],
                         f"pse_edge:name_change:{a['circular']}"))

    df = pl.DataFrame(rows, schema=SCHEMA, orient="row") if rows else pl.DataFrame(
        schema=SCHEMA)
    # one row per action: amendments repeat it; keep the earliest public version
    key = ["symbol", "kind", "ex_date", "ratio", "cash"]
    df = (df.sort("as_of").unique(subset=key, keep="first", maintain_order=True)
            .sort(["symbol", "as_of", "kind"]))
    if df.filter(pl.col("kind") == "rename").height:  # one rename per company per year
        ren = (df.filter(pl.col("kind") == "rename")
                 .with_columns(pl.col("as_of").dt.year().alias("_y"))
                 .unique(subset=["symbol", "_y"], keep="first", maintain_order=True)
                 .drop("_y"))
        df = pl.concat([df.filter(pl.col("kind") != "rename"), ren]).sort(
            ["symbol", "as_of", "kind"])
    rep.kinds = Counter(df["kind"].to_list())
    rep.requests = edge.network
    return df


def actions_path(root: Path | str | None = None) -> Path:
    return store._root(root) / TRUTH_DIR / ACTIONS


def run(root: Path | str | None = None, symbols: list[str] | None = None,
        refresh: bool = False) -> ActionsReport:
    """Fetch, parse and write actions.parquet. Returns the report (check .failed)."""
    r = store._root(root)
    rep = ActionsReport()
    df = collect(Edge(r, refresh), symbols, rep)
    out = actions_path(r)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    rep.path = out
    return rep


def load(root: Path | str | None = None) -> pl.DataFrame | None:
    """actions.parquet cast to the schema, or None if it does not exist."""
    p = actions_path(root)
    return pl.read_parquet(p).select(list(SCHEMA)).cast(SCHEMA) if p.exists() else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(store.default_root()))
    ap.add_argument("--symbols", default=None, help="comma list; default all active")
    ap.add_argument("--refresh", action="store_true", help="ignore the raw cache")
    ap.add_argument("--allow-partial", action="store_true",
                    help="exit 0 even if some companies failed (they are still listed)")
    a = ap.parse_args(argv)
    rep = run(Path(a.root), a.symbols.split(",") if a.symbols else None, a.refresh)
    print(rep.summary())
    if rep.failed and not a.allow_partial:
        sys.exit(f"INCOMPLETE: {len(rep.failed)} failed (see above)")


if __name__ == "__main__":
    main()
