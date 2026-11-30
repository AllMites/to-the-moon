---
to: joseph
from: daniel
title: Paper 1: supply authors, affiliations and ethics wording
status: open
---
Paper 1 draft is in `paper/paper.md`. It has three markers that need people, not data: `[AUTHORS]`, `[AFFILIATION]` and `[ETHICS]` (full list in `paper/TODO.md`).
1. Ask the BSP professor: who is listed as author and in what order, which affiliation line each author uses, and what ethics wording or review status the paper needs (paper 1 uses synthetic agents only, no human subjects).
2. Paste the answers to Claude. It fills the markers and saves the answer in `docs/decisions.md`.
Done when `grep -n "\[AUTHORS\|\[AFFILIATION\|\[ETHICS" paper/paper.md` finds nothing.
