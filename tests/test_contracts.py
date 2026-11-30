from dataclasses import FrozenInstanceError
from datetime import date

import pytest

from ttm.contracts import Bar, Decision


def test_bar_and_decision_frozen():
    b = Bar("PSEI", date(2000, 1, 3), 1, 2, 0.5, 1.5, 10, date(2000, 1, 3))
    d = Decision("PSEI", date(2000, 1, 3), "buy", 0.5)
    for obj in (b, d):
        with pytest.raises(FrozenInstanceError):
            obj.symbol = "X"
