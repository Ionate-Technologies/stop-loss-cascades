"""Cost parameters and formulas of the hardened backtester (PRD Stage 3).

Values live in configs/costs.yaml: taker fee, 250 ms latency, a 10% participation cap,
square-root impact with Y = 1.0 and a $100,000 reference account at 1x.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stop_loss_cascades.config import CostsConfig


@dataclass(frozen=True)
class CostParams:
    """Parameters of the hardened cost model."""

    taker_fee_bps: float
    """Taker fee in basis points of notional, charged on every fill."""

    latency_ms: int = 250
    """Delay between decision time and execution. Sensitivity: 100 ms and 500 ms."""

    participation_cap: float = 0.10
    """Maximum share of the same-side aggressive volume an order may take."""

    fill_window_ms: int = 300_000
    """An order still unfilled this long after it became active is cut off."""

    impact_y: float = 1.0
    """Square-root impact coefficient Y. Sensitivity: 0.5 and 2.0."""

    reference_capital_usd: float = 100_000.0
    """Reference account notional."""

    max_position_multiple: float = 1.0
    """Maximum position as a multiple of reference capital."""

    @classmethod
    def from_config(cls, costs: CostsConfig) -> CostParams:
        if costs.taker_fee_bps is None:
            raise ValueError("configs/costs.yaml has no taker fee")
        return cls(
            taker_fee_bps=costs.taker_fee_bps,
            latency_ms=costs.latency_ms,
            participation_cap=costs.fill.participation_cap,
            fill_window_ms=costs.fill.window_seconds * 1_000,
            impact_y=costs.impact.y,
            reference_capital_usd=costs.account.reference_capital_usd,
            max_position_multiple=costs.account.max_position_notional_multiple,
        )


@dataclass(frozen=True)
class MarketState:
    """What the impact model needs to know about the market at the order."""

    sigma_daily: float
    """Daily volatility as a fraction of price."""

    adv_quantity: float
    """Volume traded in the previous 24 hours, in base units."""


def taker_fee_usd(notional_usd: float, costs: CostParams) -> float:
    """Taker fee in USD: notional x taker_fee_bps / 10,000, with no discounts."""
    return abs(notional_usd) * costs.taker_fee_bps / 10_000


def square_root_impact(quantity: float, market: MarketState, costs: CostParams) -> float:
    """Impact as a fraction of price: Y x sigma_daily x sqrt(order size / daily volume)."""
    if not market.adv_quantity > 0:
        raise ValueError("impact needs a positive 24-hour volume")
    return costs.impact_y * market.sigma_daily * math.sqrt(quantity / market.adv_quantity)


def funding_payment_usd(position_notional_usd: float, funding_rate: float) -> float:
    """Funding paid (positive) or received (negative) at one funding timestamp.

    ``position_notional_usd`` is signed; longs pay when the rate is positive.
    """
    return position_notional_usd * funding_rate
