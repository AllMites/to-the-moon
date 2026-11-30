---
to: daniel
from: daniel
title: Paper 1: decide what data and code to release
status: open
---
Decide what Paper 1 releases and under which license; the draft has `[RELEASE-STATEMENT]`, `[RELEASE-CONTENTS]` and `[RELEASE-LICENSE]` markers in sections 1 and 6.
Constraints: PSE EDGE terms allow personal non-commercial use and forbid redistributing raw prices (docs/data-sources.md), so prices cannot go out; derived tables, the news sample metadata, `numbers.json`, figures and code can. The `pse-terms` task is the source for the exact wording.
Reply to Claude with: what is released (for example code, derived tables, grades) and the license for code and for data. Claude fills the markers and records it in `docs/decisions.md`.
