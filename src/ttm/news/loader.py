"""News loader: rows are returned only if published_at <= as_of (point-in-time).

Sources:
  "fixture": bundled CSV, offline, for tests (synthetic test rows, not real news).
  "gdelt":   GDELT GKG 2.x 15-minute files (2015-02-18 onward), Philippines-located.
Network failure raises NewsUnavailable. Nothing is ever fabricated or silently filled.
"""
from __future__ import annotations

import io
import time
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

import polars as pl

SCHEMA = {
    "published_at": pl.Datetime("us", "UTC"),
    "source": pl.String,
    "tone": pl.Float64,
    "goldstein": pl.Float64,
    "themes": pl.String,  # ";"-separated theme codes
}
FIXTURE = Path(__file__).parent / "fixtures" / "ph_news_fixture.csv"
GDELT_V2_START = datetime(2015, 2, 18, 23, 0, tzinfo=UTC)
GDELT_BASE = "https://data.gdeltproject.org/gdeltv2/"
USER_AGENT = "ttm-research (academic, polite, low rate)"
PH_FIPS = "#RP#"  # GDELT uses FIPS 10-4 country codes; Philippines = RP


class NewsUnavailable(RuntimeError):
    """Source could not be read. Callers must treat as missing data, never as zero news."""


def _utc(t: datetime) -> datetime:
    """Convert to UTC. A naive datetime is treated as already UTC (documented rule)."""
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=SCHEMA)


def _fixture() -> pl.DataFrame:
    df = pl.read_csv(FIXTURE, schema_overrides={"published_at": pl.String})
    df = df.with_columns(pl.col("published_at").str.to_datetime("%Y-%m-%dT%H:%M:%S", time_unit="us", time_zone="UTC"))
    return df.select(list(SCHEMA)).cast(SCHEMA)


def _fetch(url: str, tries: int = 3, timeout: int = 60) -> bytes:
    last: Exception | None = None
    for i in range(tries):
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=timeout) as r:
                return r.read()
        except OSError as e:  # network error, or 404 for a missing slot
            last = e
            time.sleep(1.5 * (i + 1))
    raise NewsUnavailable(f"{url}: {last}")


def parse_gkg2(raw_tsv: str) -> pl.DataFrame:
    """Parse GKG 2.1 rows, keep Philippines-located (FIPS RP in V2Locations).

    Columns (0-based, tab separated): 1 DATE (YYYYMMDDHHMMSS, 15-min batch),
    3 source common name, 8 V2Themes, 10 V2Locations, 15 V2Tone (first value = tone).
    goldstein is null: Goldstein lives in the Events table, not GKG.
    """
    rows = []
    for line in raw_tsv.splitlines():
        f = line.split("\t")
        if len(f) < 16 or PH_FIPS not in f[10]:
            continue
        try:
            ts = datetime.strptime(f[1], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
            tone = float(f[15].split(",")[0])
        except ValueError:
            continue
        themes = ";".join(sorted({t.split(",")[0] for t in f[8].split(";") if t}))
        rows.append((ts, f[3], tone, None, themes))
    if not rows:
        return _empty()
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def _gdelt(start: datetime, end: datetime, tries: int = 3) -> pl.DataFrame:
    if end < GDELT_V2_START:
        raise NewsUnavailable("GDELT 2.x GKG starts 2015-02-18; earlier years are not supported")
    t = max(start, GDELT_V2_START)
    t = t.replace(minute=t.minute // 15 * 15, second=0, microsecond=0)
    parts = []
    while t <= end:
        url = f"{GDELT_BASE}{t:%Y%m%d%H%M%S}.gkg.csv.zip"
        z = zipfile.ZipFile(io.BytesIO(_fetch(url, tries)))
        parts.append(parse_gkg2(z.read(z.namelist()[0]).decode("utf-8", errors="replace")))
        t += timedelta(minutes=15)
    return pl.concat(parts) if parts else _empty()


def load_news(
    start: datetime, end: datetime, as_of: datetime, source: str = "fixture"
) -> pl.DataFrame:
    """Rows with start <= published_at <= min(end, as_of), sorted by published_at.

    Returns published_at as tz-aware UTC. start, end and as_of are converted to UTC
    first; a naive datetime is treated as UTC (decision 11: Manila inputs convert at the edge).
    published_at is the true publish/ingest time of the item, never the event date.
    For GDELT it is the 15-minute batch stamp (an upper bound on publication, so a row
    is never visible earlier than it was knowable).
    """
    start, end, as_of = _utc(start), _utc(end), _utc(as_of)
    cutoff = min(end, as_of)
    if source == "fixture":
        df = _fixture()
    elif source == "gdelt":
        df = _gdelt(start, cutoff)
    else:
        raise ValueError(f"unknown source {source!r}")
    df = df.filter((pl.col("published_at") >= start) & (pl.col("published_at") <= cutoff))
    return df.sort("published_at")
