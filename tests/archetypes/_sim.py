"""Tiny test-only replay loop: fills target weights at the decision-day close, no fees."""
from __future__ import annotations

import random
from datetime import date, timedelta

from ttm.contracts import Bar


def make_bars(symbol: str, n: int, drift: float, vol: float = 0.01, seed: int = 0,
              start: date = date(2020, 1, 1), p0: float = 100.0) -> list[Bar]:
    rng = random.Random(f"{symbol}:{seed}")
    bars, px, d = [], p0, start
    while len(bars) < n:
        if d.weekday() < 5:
            px *= 1.0 + drift + vol * rng.gauss(0, 1)
            bars.append(Bar(symbol, d, px, px, px, px, 1000.0, d))
        d += timedelta(days=1)
    return bars


def simulate(policy, full: dict[str, list[Bar]], cash: float = 100_000.0, start_at: int = 0):
    """Returns (decisions_by_day: list[(day, list[Decision])], final_holdings, final_cash)."""
    n = len(next(iter(full.values())))
    holdings: dict[str, float] = {}
    log = []
    for i in range(start_at, n):
        hist = {s: b[: i + 1] for s, b in full.items()}
        today = hist[next(iter(hist))][-1].day
        decisions = policy.decide(today, hist, cash, dict(holdings))
        log.append((today, decisions))
        px = {s: b[-1].close for s, b in hist.items()}
        pv = cash + sum(q * px[s] for s, q in holdings.items())
        ordered = sorted(decisions, key=lambda d: d.action != "sell")  # sells first
        for dec in ordered:
            delta = dec.weight * pv / px[dec.symbol] - holdings.get(dec.symbol, 0.0)
            if dec.action == "sell":
                delta = min(delta, 0.0)
            elif dec.action == "buy":
                delta = max(delta, 0.0)
                delta = min(delta, cash / px[dec.symbol])
            else:
                delta = 0.0
            holdings[dec.symbol] = holdings.get(dec.symbol, 0.0) + delta
            cash -= delta * px[dec.symbol]
    return log, holdings, cash


def assert_valid(log, symbols):
    for today, decisions in log:
        total = 0.0
        for d in decisions:
            assert d.symbol in symbols
            assert d.day == today
            assert d.action in {"buy", "sell", "hold"}
            assert 0.0 <= d.weight <= 1.0
            total += d.weight
        assert total <= 1.0 + 1e-9
