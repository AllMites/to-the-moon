# to-the-moon (TTM)

Two people, two Claudes (Daniel, Joseph). The repo is the shared brain: read these before working, update them when facts change.

- `docs/idea-01-feasibility.md`: the idea, prior art, plan.
- `docs/decisions.md`: decisions and why. Append, do not rewrite.
- `roadmap/JOSEPH-START.md`: Joseph setup. `passbox/`: tasks handed between people (see passbox/README.md); the startup hook flags yours.
- `roadmap/LANES.md`: lane plan and status. `roadmap/HUMAN.md`: tasks only a person can do.

## Rules
- Start of session: `git pull`. End of session: commit and push your branch.
- Never commit to `main` directly unless you are Daniel's Claude merging a finished lane. Work on a branch named `<person>/<topic>`.
- Joseph is non-technical on code: explain in plain words, do the git for him, give him concrete one-step tasks.
- No secrets, no data files (data/ is gitignored). Fees and tax live in `config/fees.toml`, never hardcoded.
- Gate before merge: `gates/run.sh`.
