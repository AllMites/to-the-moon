"""PSE fee and tax model. Values come from config/fees.toml, never from code."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_FEES_PATH = Path(__file__).resolve().parents[3] / "config" / "fees.toml"


@dataclass(frozen=True)
class FeeModel:
    """All rates are fractions of gross trade value; minimum is in PHP."""
    commission_rate: float
    commission_minimum: float
    vat_rate: float
    pse_fee_rate: float
    sccp_fee_rate: float
    sales_tax_rate: float
    min_order_value: float = 0.0  # PHP; engine ignores smaller orders (no-trade band)

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0:
                raise ValueError(f"fee field {name} must be >= 0, got {value}")

    @classmethod
    def zero(cls) -> FeeModel:
        return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def breakdown(self, gross: float, side: str) -> dict[str, float]:
        """Fee components for one trade of `gross` PHP. side is "buy" or "sell"."""
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be buy or sell, got {side!r}")
        if gross <= 0:
            return dict.fromkeys(
                ("commission", "vat", "pse_fee", "sccp_fee", "sales_tax"), 0.0)
        commission = max(gross * self.commission_rate, self.commission_minimum)
        return {
            "commission": commission,
            "vat": commission * self.vat_rate,
            "pse_fee": gross * self.pse_fee_rate,
            "sccp_fee": gross * self.sccp_fee_rate,
            "sales_tax": gross * self.sales_tax_rate if side == "sell" else 0.0,
        }

    def total(self, gross: float, side: str) -> float:
        return sum(self.breakdown(gross, side).values())

    def max_buy_gross(self, cash: float) -> float:
        """Largest gross buy value whose gross + fees fits in `cash`."""
        if cash <= 0:
            return 0.0
        exch = self.pse_fee_rate + self.sccp_fee_rate
        vat = 1.0 + self.vat_rate
        # Case 1: commission above its minimum, fees are linear in gross.
        g = cash / (1.0 + self.commission_rate * vat + exch)
        if g * self.commission_rate >= self.commission_minimum:
            return g
        # Case 2: minimum commission applies.
        g = (cash - self.commission_minimum * vat) / (1.0 + exch)
        return max(g, 0.0)


def load_fees(path: str | Path | None = None) -> FeeModel:
    """Read config/fees.toml (or `path`) into a FeeModel."""
    with open(path or DEFAULT_FEES_PATH, "rb") as fh:
        cfg = tomllib.load(fh)
    return FeeModel(
        commission_rate=float(cfg["commission"]["rate"]),
        commission_minimum=float(cfg["commission"]["minimum"]),
        vat_rate=float(cfg["commission"]["vat_rate"]),
        pse_fee_rate=float(cfg["exchange"]["pse_fee_rate"]),
        sccp_fee_rate=float(cfg["exchange"]["sccp_fee_rate"]),
        sales_tax_rate=float(cfg["tax"]["sales_tax_rate"]),
        min_order_value=float(cfg["trading"]["min_order_value"]),
    )
