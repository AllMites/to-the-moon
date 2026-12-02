"""Per-trade cost as a fraction of traded value. Rates come from config/fees.toml."""
from __future__ import annotations

import numpy as np

from ttm.engine.fees import FeeModel, load_fees


def cost_frac(side: str, spread: np.ndarray, fees: FeeModel | None = None) -> np.ndarray:
    """Cost of one trade: commission*(1+VAT) + PSE fee + SCCP fee + sales tax (sells) + half spread.

    The minimum commission is ignored here (it depends on order size, not on value fraction).
    """
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be buy or sell, got {side!r}")
    f = fees or load_fees()
    fixed = (f.commission_rate * (1.0 + f.vat_rate) + f.pse_fee_rate + f.sccp_fee_rate
             + (f.sales_tax_rate if side == "sell" else 0.0))
    return fixed + 0.5 * np.asarray(spread, dtype=float)


def round_trip(spread: np.ndarray, fees: FeeModel | None = None) -> np.ndarray:
    """Buy plus sell cost as a fraction of value."""
    return cost_frac("buy", spread, fees) + cost_frac("sell", spread, fees)
