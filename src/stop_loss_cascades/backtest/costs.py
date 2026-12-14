"""Cost parameters for the hardened backtester (PRD Stage 3).

Holds the cost-model parameters from the plan: taker fee (set in Stage 0 from Binance's
published USD-M base-tier schedule), 250 ms latency, a 10% participation cap, square-root
impact with Y = 1.0, and a $100,000 reference account with a 1x maximum position. Real
values live in configs/costs.yaml; this module only defines the shapes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostParams:
    """Parameters of the hardened cost model. No logic."""

    taker_fee_bps: float | None
    """Taker fee in basis points; None until set from the fee schedule (Stage 0)."""

    latency_ms: int = 250
    """Delay between decision time and execution. Sensitivity: 100 ms and 500 ms."""

    participation_cap: float = 0.10
    """Maximum share of the subsequent same-direction aggressive volume the order may take."""

    impact_y: float = 1.0
    """Square-root impact coefficient Y. Sensitivity: 0.5 and 2.0."""

    reference_capital_usd: float = 100_000.0
    """Reference account notional."""

    max_position_multiple: float = 1.0
    """Maximum position as a multiple of reference capital."""


def taker_fee_usd(notional_usd: float, costs: CostParams) -> float:
    """Return the taker fee in USD for an order of the given notional.

    Rule: every simulated order is a taker order, fee = notional x taker_fee_bps / 10,000,
    with no discounts.
    """
    raise NotImplementedError("TODO(Stage 3): taker fee in USD from notional and fee bps")


def funding_payment_usd(
    position_notional_usd: float, funding_rate: float, costs: CostParams
) -> float:
    """Return the funding paid (positive) or received (negative) at one funding timestamp.

    Rule: open positions pay or receive the actual funding rate at each funding timestamp;
    longs pay when the rate is positive.
    """
    raise NotImplementedError("TODO(Stage 3): funding payment at a funding timestamp")
