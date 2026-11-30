# News coverage for the Philippines (checked 2026-11-30)

Method: read GDELT's own file indexes and master file list (data.gdeltproject.org), plus the GDELT 2.0 announcement. One real fetch of a 2020 GKG slot returned 12 Philippines rows in a 45-minute window (loader smoke test). "Unverified" marks anything not seen in those sources.

## GDELT products and start dates

| Product | Files seen in the index | Start | Time resolution | Gives |
|---|---|---|---|---|
| Events 1.0 | yearly zips 1979-2005, monthly 2006 to 2013-03, daily from 2013-04-01 | 1979 | event date (SQLDATE) | GoldsteinScale, AvgTone, actor and geo codes, source URL |
| GKG 1.0 | daily files from 2013-04-01 | 2013-04-01 | daily file | tone, themes, locations, persons, orgs |
| Events 2.0 | 15-minute files, master list begins 2015-02-18 23:00 UTC | 2015-02-18 | 15 min (DATEADDED) | Goldstein, AvgTone, plus a Mentions table with a per-article publish time |
| GKG 2.x | 15-minute files, same start | 2015-02-18 | 15 min | V2Tone, V2Themes (100+ more themes than 1.0), V2Locations |

Notes
- The GDELT 2.0 announcement states streams begin 19 Feb 2015 and that 1.0 would be maintained through spring 2015 with a 2.0-format backfile to 1979 planned. The master file list shows 2015-02-18 23:00 as the first slot. The backfile as a published product was not confirmed here (unverified). The 1979-2013 reduced events file is listed on the events index.
- Philippines filter: GDELT uses FIPS country codes, so the Philippines is `RP`, not `PH`. The loader matches `#RP#` in V2Locations.
- Goldstein exists in Events only, not GKG. The loader returns `goldstein` null for GKG rows. Joining Events to GKG by source URL is possible (unverified, not built).
- GKG 1.0 and Events before 2013-04 do not carry an intraday publish time in the files seen. Whether Events 1.0 has DATEADDED is unverified.

## Per-year verdict (Philippines)

"Row volume" for the Philippines per year was NOT measured (unverified); only product availability is verified. Before relying on a year, count PH rows.

| Years | Tone | Goldstein | Themes | Publish time | Verdict |
|---|---|---|---|---|---|
| 1979-2000 | event-level AvgTone | yes (Events) | none | event date only | Not usable. Event-coded, thin, no true publish time |
| 2001-2005 | AvgTone (Events) | yes | none | event date only | Not usable for point-in-time features |
| 2006-2013-03 | AvgTone (Events) | yes | none | event date only | Weak. Event date is not publish date; leakage risk of a day or more |
| 2013-04 to 2015-02 | GKG 1.0 tone + Events | Events only | yes (GKG 1.0) | daily | Usable with a one-day lag (treat as published end of day) |
| 2015-02-18 onward | GKG 2 tone | Events 2 only | yes, richer | 15 min | Usable. Best quality |

Plain verdict: news features are usable from 2015-02-18 (15-minute stamps), and from 2013-04-01 with a daily lag. Before that, GDELT gives event-coded Events data with no true publish time, so it fails the point-in-time rule (decisions 7 and 5). For 2000-2013 the paper should either run without news features, or use a PH archive (below) after a licence check. This also means news-aware archetypes can only be graded on 2015 onward, roughly 10 years. 10-year labels with news features exist only for starts in 2015.

Caveats: GDELT tone is an automated score; whether published files are ever reprocessed or slots dropped is unverified. Missing 15-minute slots raise `NewsUnavailable`; they are never filled.

## PH archives (one robots.txt request each, polite user agent, no scraping)

| Outlet | robots.txt result | Archive depth | Terms | Status |
|---|---|---|---|---|
| Inquirer | allows `*` except admin and feed paths; GPTBot blocked entirely | unverified; a columnist reports the online archive is incomplete | reuse requires written permission from Publisher/Editor (from search snippet, terms page URL guessed returned 404) | Needs written permission before any bulk use |
| Philstar | allows `*` except admin, feeds and some scripts | FAQ (2010) describes browse-by-date and date-range search; start year unverified | not fetched, unverified | Archive exists; depth and terms to confirm |
| BusinessWorld | no disallow rules, sitemap listed | unverified (page listings run to deep page numbers, depth not confirmed) | not fetched, unverified | Terms to confirm |
| Manila Bulletin | blocked by a Cloudflare challenge (HTTP 403); not bypassed | unverified | not fetched, unverified | Cannot test without bypassing bot protection; skip unless permission |

robots.txt is not a licence. Text mining of archived articles for research may still need publisher permission. Ask via the BSP professors (see roadmap/HUMAN.md) if archives are wanted for 2000-2013.

## Loader

`ttm.news.load_news(start, end, as_of, source="fixture"|"gdelt")` returns `published_at, source, tone, goldstein, themes`, only rows with `published_at <= min(end, as_of)`. The `gdelt` source covers 2015-02-18 onward and fetches 15-minute GKG slots (one request per slot, so large ranges are slow; cache before bulk use). `published_at` is the batch stamp, an upper bound on true publication. The fixture is synthetic test data and not news.
