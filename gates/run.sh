#!/usr/bin/env bash
# gates/run.sh            full gate: ruff + pytest
# gates/run.sh --fast F.. fast gate: ruff on files, pytest on matching tests
set -e
cd "$(dirname "$0")/.."
if [ "$1" = "--fast" ]; then
  shift
  uv run ruff check "$@"
  uv run pytest -q -x $(for f in "$@"; do b=$(basename "$f" .py); ls tests/**/test_"$b".py tests/test_"$b".py 2>/dev/null; done)
else
  uv run ruff check src tests
  uv run pytest -q
fi
