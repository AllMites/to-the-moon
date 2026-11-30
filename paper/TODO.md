# Paper 1: markers left for humans

Each marker is bracketed in `paper/paper.md`. Find them with `grep -n "\[[A-Z-]*:" paper/paper.md`.

| Marker | Where | Who | Passbox task |
|---|---|---|---|
| `[AUTHORS: to be supplied]` | title block | Joseph | 2026-12-01-joseph-paper-authors-ethics |
| `[AFFILIATION: to be supplied]` | title block | Joseph | same |
| `[ETHICS: wording and status to be supplied by the authors]` | Section 6 | Joseph (ask the professor) | same |
| `[RELEASE-STATEMENT: ...]` | Sections 1 and 6 | Daniel | 2026-12-01-daniel-data-release |
| `[RELEASE-CONTENTS: ...]` | Section 6 | Daniel | same |
| `[RELEASE-LICENSE: ...]` | Section 6 | Daniel | same |
| `[CONFIRM: exact flags of the final run]` | Appendix A step 3 | whoever ran the final runs |  |
| `[CONFIRM: paths used for the final numbers.json]` | Appendix A step 6 | whoever ran `ttm.eval` |  |

## Numbers not available (written as "not available" in the text)

- `horizon_flip_share`, `n_ten_year_windows`: no honest out-of-sample 10 year result (decision 20).
- `calibration_sources`: archetype ranges are design choices, not estimates (docs/archetypes.md).
- `heldout_archetypes`: none held out in the run.
- `size_grid`: not stored in any output table.
- `real_proxy_result`: no real data.

## Other open items

- Regenerate `paper/figures/` (figures and `tab01` to `tab08`) with `python -m ttm.eval` against the final data, so they match `numbers.json`. The tab CSVs in the main checkout predate it (tab05 shows N=55,161 and no news ablation; tab08 is absent), so none was copied here and the paper cites tables only by filename.
- Fee rates in `config/fees.toml` are placeholders until PSE confirms (decision 4). The paper says so and states no rate.
- Citations in `refs.bib` were read at abstract level or recalled from memory; verify before submission, especially the seven archetype references added in this lane.
- The prior-art claim "not found" rests on web-search level checks.
