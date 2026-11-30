"""Optional TypeSafe Jev adapter. Interface stub only: off by default, never in headline results.

Jev's training cutoff is unknown (lookahead risk), so decisions item 5 excludes it from the
headline result. It raises NotImplementedError unless TTM_JEV_API_KEY is set, and even then
no call is implemented yet.
"""
from __future__ import annotations

import os

import polars as pl

ENV_KEY = "TTM_JEV_API_KEY"


class JevFeatures:
    """Per-document typed probabilities from Jev (Noul yes/no, Score graded). Not implemented."""

    def __init__(self, questions: list[str]) -> None:
        if not os.environ.get(ENV_KEY):
            raise NotImplementedError(
                f"Jev adapter is off by default; set {ENV_KEY} to enable (access required)")
        self.questions = list(questions)

    def score(self, news: pl.DataFrame) -> pl.DataFrame:
        raise NotImplementedError("Jev API call not implemented; interface stub only")
