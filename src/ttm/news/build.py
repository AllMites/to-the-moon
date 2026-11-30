"""Build data/news.parquet: a deterministic daily sample of GDELT 2 GKG slots (Philippines rows).

Sampling rule (decision 25): the slots at 00:00, 12:00 and 18:00 UTC of every calendar day
from 2015-02-19 to 2026-11-27. For trading day D the pre-open set is D-1 12:00, D-1 18:00 and
D 00:00 UTC, all before the PSE open (01:30 UTC). Rows are kept when V2Locations marks the
Philippines (FIPS RP, the loader's filter). published_at is the slot time (a row stamp later
than the slot is clamped to it). Missing (HTTP 404) and failed slots are recorded as gaps in
the checkpoint and never filled.

    python -m ttm.news.build --out data/news.parquet --workers 8 --resume
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import threading
import time
import zipfile
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import polars as pl

from ttm.news.loader import GDELT_BASE, SCHEMA, USER_AGENT, parse_gkg2

log = logging.getLogger("ttm.news.build")
FIRST_DAY = date(2015, 2, 19)
LAST_DAY = date(2026, 11, 27)
SLOT_HOURS = (0, 12, 18)
# bytes, or None for a missing slot (HTTP 404); raises on any other error
Fetcher = Callable[[str], bytes | None]


def sample_slots(first: date = FIRST_DAY, last: date = LAST_DAY, hours: tuple[int, ...] = SLOT_HOURS) -> list[datetime]:
    out, d = [], first
    while d <= last:
        out += [datetime(d.year, d.month, d.day, h, tzinfo=UTC) for h in hours]
        d += timedelta(days=1)
    return out


def slot_url(slot: datetime) -> str:
    return f"{GDELT_BASE}{slot:%Y%m%d%H%M%S}.gkg.csv.zip"


def http_fetch(url: str, timeout: int = 120) -> bytes | None:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(req, timeout=timeout) as r:
            return r.read()
    except HTTPError as e:
        if e.code == 404:
            return None
        raise


def parse_slot(raw_zip: bytes, slot: datetime) -> pl.DataFrame:
    """Philippines rows of one GKG file; published_at = slot time, never later."""
    z = zipfile.ZipFile(io.BytesIO(raw_zip))
    df = parse_gkg2(z.read(z.namelist()[0]).decode("utf-8", errors="replace"))
    cap = pl.lit(slot).dt.cast_time_unit("us")
    return df.with_columns(pl.min_horizontal(pl.col("published_at"), cap).alias("published_at"))


def fetch_with_retry(
    fetch: Fetcher, url: str, tries: int = 5, sleep: Callable[[float], None] = time.sleep
) -> bytes | None:
    for i in range(tries):
        try:
            return fetch(url)
        except Exception as e:
            if i == tries - 1:
                raise
            wait = min(60.0, 2.0 * 2**i)
            log.warning("retry %d %s: %s (sleep %.0fs)", i + 1, url[-26:], e, wait)
            sleep(wait)
    return None


class Store:
    """Checkpoint (jsonl, one line per finished slot) plus one parquet part per slot with rows."""

    def __init__(self, root: Path):
        self.parts = root / "news_parts"
        self.ckpt = root / "news.checkpoint.jsonl"
        self.parts.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def load(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if self.ckpt.exists():
            for line in self.ckpt.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    out[rec["slot"]] = rec  # last record wins
        return out

    def record(self, slot: datetime, status: str, rows: int, df: pl.DataFrame | None = None, err: str = "") -> None:
        key = f"{slot:%Y%m%d%H%M%S}"
        if df is not None and df.height:
            df.write_parquet(self.parts / f"{key}.parquet")
        with self.lock, self.ckpt.open("a") as f:
            f.write(json.dumps({"slot": key, "status": status, "rows": rows, "err": err}) + "\n")

    def combine(self, out: Path) -> pl.DataFrame:
        files = sorted(self.parts.glob("*.parquet"))
        df = pl.concat([pl.read_parquet(p) for p in files]) if files else pl.DataFrame(schema=SCHEMA)
        df = df.cast(SCHEMA).sort("published_at")
        out.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out)
        return df


def run(
    out: Path,
    workers: int = 8,
    resume: bool = False,
    fetch: Fetcher = http_fetch,
    slots: list[datetime] | None = None,
    tries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    workers = max(1, min(workers, 8))
    slots = sample_slots() if slots is None else slots
    store = Store(out.parent)
    if not resume:
        for p in store.parts.glob("*.parquet"):
            p.unlink()
        store.ckpt.unlink(missing_ok=True)
    done = store.load()
    todo = [s for s in slots if done.get(f"{s:%Y%m%d%H%M%S}", {}).get("status") not in ("ok", "missing")]
    log.info("slots %d, done %d, todo %d, workers %d", len(slots), len(slots) - len(todo), len(todo), workers)

    def work(slot: datetime) -> str:
        try:
            raw = fetch_with_retry(fetch, slot_url(slot), tries, sleep)
        except Exception as e:  # noqa: BLE001
            store.record(slot, "failed", 0, err=str(e)[:200])
            return "failed"
        if raw is None:
            store.record(slot, "missing", 0)
            return "missing"
        try:
            df = parse_slot(raw, slot)
        except Exception as e:  # noqa: BLE001
            store.record(slot, "failed", 0, err=f"parse: {e}"[:200])
            return "failed"
        store.record(slot, "ok", df.height, df)
        return "ok"

    t0, n = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, s) for s in todo]
        for fu in as_completed(futs):
            n += 1
            fu.result()
            if n % 100 == 0 or n == len(todo):
                el = time.time() - t0
                log.info("%d/%d slots, %.0fs elapsed, eta %.0fs", n, len(todo), el, el / n * (len(todo) - n))
    df = store.combine(out)
    log.info("wrote %s: %d rows", out, df.height)
    return coverage(store.load(), slots, df)


def coverage(ckpt: dict[str, dict], slots: list[datetime], df: pl.DataFrame) -> dict:
    per: dict[int, dict] = defaultdict(lambda: {"slots": 0, "ok": 0, "missing": 0, "failed": 0, "rows": 0})
    for s in slots:
        rec = ckpt.get(f"{s:%Y%m%d%H%M%S}")
        y = per[s.year]
        y["slots"] += 1
        y[rec["status"] if rec else "failed"] += 1
        y["rows"] += rec["rows"] if rec else 0
    days = defaultdict(set)
    if df.height:
        for d in df["published_at"].dt.date().unique().to_list():
            days[d.year].add(d)
    for y, v in per.items():
        v["days_with_data"] = len(days.get(y, ()))
    return dict(sorted(per.items()))


def render_markdown(summary: dict) -> str:
    lines = [
        "| Year | Slots sampled | Slots ok | Missing (404) | Failed | PH rows | Days with data |",
        "|---|---|---|---|---|---|---|",
    ]
    tot: dict[str, int] = defaultdict(int)
    keys = ("slots", "ok", "missing", "failed", "rows", "days_with_data")
    for y, v in summary.items():
        lines.append("| " + " | ".join([str(y), *(str(v[k]) for k in keys)]) + " |")
        for k in keys:
            tot[k] += v[k]
    lines.append("| all | " + " | ".join(str(tot[k]) for k in keys) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ttm.news.build")
    ap.add_argument("--out", type=Path, default=Path("data/news.parquet"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summary", type=Path, default=None, help="write the coverage table here as markdown")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    md = render_markdown(run(a.out, a.workers, a.resume))
    if a.summary:
        a.summary.write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
