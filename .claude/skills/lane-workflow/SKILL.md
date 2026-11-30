---
name: lane-workflow
description: Run a multi-lane build with model routing and a usage tier. Use when the user says "lane workflow", "run lanes", "plan lanes", "/lane-workflow", or asks for waves of parallel build sessions with proper model routing. args = goal plus optional `usage=high|medium|low` (default high). High = full routing plus per-lane reviews. Medium = cheaper model classes, merged reviews. Low = minimal or no reviews.
---

# Lane workflow

Planner designs lanes and waves, builders build in isolated worktrees, reviewers check, main session merges. Pick the usage tier from `args` (`usage=...`); default `high`. State the tier and the lane table back in 5 lines max, then run.

## 1. Plan (planner = the current session model)

- Split the goal into lanes by FILE SET. Lanes touching the same files go in different waves; same wave = disjoint files.
- Write `roadmap/LANES.md` (or the repo's equivalent): lane id, subject, file set, wave, model, effort, depends-on, done-when.
- Every lane brief is self-contained and tight: repo path, worktree, branch, file set it may edit, what done looks like, the gate command, commit trailer, "do not merge, push, or switch branches". Link design docs, do not retype them.
- Split out the HUMAN lane: tasks only the user or their non-technical partner can do (messaging professors, accounts, keys, phone tests, signing agreements). One concrete step each, plain words, with who/what/where. Never block a build lane on it.
- Anything needing the user's judgment: batch into one decision board (see `audit-decide-build` rule), not a chat list.

## 2. Model routing by tier

Lane kinds: **art** (visual/motion/assets), **low-risk** (copy, CSS, mechanical refactor, tests, docs, scripts, research), **core** (auth, sync, payments, migrations, major architecture, ambiguous scope), **review**.

| Kind | high (default) | medium | low |
|---|---|---|---|
| Planner | session model (Fable) | session model, short plan | session model, shortest plan |
| art | Opus 5.5 medium | Opus 5.5 medium | Sonnet |
| low-risk | Sonnet, tight brief | Sonnet, tight brief | Sonnet, tight brief |
| core | Opus 5.5 medium | Opus 5.5 medium | Opus 5.5 low |
| ambiguous research | Opus medium | Sonnet | Sonnet |
| Review | one Opus **high** reviewer per lane + one visual audit per UI wave | one Opus medium reviewer per WAVE (all lanes in the diff); visual audit only on UI-heavy waves; low-risk lanes unreviewed | none beyond the project gate; one Sonnet review only for core lanes touching save/sync/auth/payment/migration |
| Gate | full gate once before merge per lane | full gate once per wave | fast gate per lane, full gate once before final merge |

Rules that hold at every tier:
- Weaker model = tighter brief and lower effort, not more reasoning.
- No fan-out workflow/ultracode unless the user asks.
- Commit trailer matches the model that wrote the commit (`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` or the Sonnet 5.5 equivalent).
- Reviewer (high/medium): edits only the lane's own file set in the lane worktree, runs the gate, commits as a SEPARATE commit. Never loosens or deletes a check, never grows a baseline/allowlist, never merges or pushes. Reports instead of fixing: anything outside the file set, design or decision changes, and non-local fixes in save/sync/auth/payment/migration paths. A fixed behavior bug leaves one check that fails without the fix.
- Main session reads the reviewer commit before merging. Watch baseline/allowlist files for growth.

## 3. Launch

- Preferred: `mcp__ccd_session__start_session`, `initiation: "user_asked"`, `context: "fresh"`, `use_worktree: true`, `source_branch` = target branch, `model`, `effort`, `wake_when_done: true`, short `name`. Title `<Project> · Build · <Lane id> <subject>`.
- If session starts are blocked (Remote Control), run lanes as background `Agent` calls with `model` and `effort`, each in its own `git worktree` (e.g. `<repo>-lanes/<lane>`), absolute paths only.
- Start a whole wave in one message. Next wave starts after the previous wave merges.

## 4. Review and merge (per tier above)

1. Lane reports done. Run its review per the tier table.
2. Main session reads lane diff summary and the reviewer commit, runs the gate once on the exact tree, merges into the target branch itself. Lanes never merge. Do not push or deploy unless the user asked.
3. Anything needing a judgment call goes to the decision board; record decisions in a decisions doc in the repo.
4. Update `LANES.md` status. Repeat waves until the goal is done.

## 5. Report

Per wave, 3 to 6 lines: lanes merged, what failed, human tasks now open, usage tier in force. Offer a tier change only if a lane stalled or usage looks high; otherwise keep going.

## Tier quick pick

- high: ship quality matters, user is fresh on usage.
- medium: normal weeks, several projects in parallel.
- low: usage tight, or lanes are mostly mechanical. Review is the first thing cut; the gate stays.
