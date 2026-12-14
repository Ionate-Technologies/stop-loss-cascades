"""Fill models for the backtester (PRD Stage 3).

Hardened: `tape_walk_fill` executes 250 ms after the decision against subsequent
same-direction aggressive trades at their volume-weighted price, taking at most 10% of
that aggressive volume, plus a square-root impact add-on (`square_root_impact_bps`, Y = 1.0).
Naive: `touch_fill` (exact level price) and `bar_close_fill` (1-minute bar close).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl

    from stop_loss_cascades.backtest.costs import CostParams
    from stop_loss_cascades.backtest.engine import Fill, SimOrder


def tape_walk_fill(order: SimOrder, tape: pl.DataFrame, costs: CostParams) -> Fill:
    """Fill a simulated order by walking the aggTrades tape (hardened).

    Rule: after `costs.latency_ms` from the decision time, a sell fills against subsequent
    aggressive-sell trades (is_buyer_maker true) at their volume-weighted price until the
    order is filled; the order takes at most `costs.participation_cap` (10%) of that
    aggressive volume, so a larger order keeps filling over later trades. Buys mirror this
    against aggressive-buy trades.
    """
    raise NotImplementedError("TODO(Stage 3): tape-walk fill with latency and participation cap")


def square_root_impact_bps(
    order_notional_usd: float,
    sigma_daily: float,
    adv_usd: float,
    costs: CostParams,
) -> float:
    """Return the square-root impact add-on in basis points.

    Rule: impact = Y x sigma_daily x sqrt(order size / average daily volume), Y = 1.0
    (`costs.impact_y`), added on top of the tape-walk price in the adverse direction.
    """
    raise NotImplementedError("TODO(Stage 3): square-root impact in basis points")


def touch_fill(order: SimOrder, level_price: float) -> Fill:
    """Naive fill at the exact level price (flaw: fill_at_touch).

    Rule: ignore latency, tape and size; the fill price equals `level_price`.
    """
    raise NotImplementedError("TODO(Stage 3): naive fill at the level price")


def bar_close_fill(order: SimOrder, bars: pl.DataFrame) -> Fill:
    """Naive fill at the close of the 1-minute bar containing the decision (flaw: bar_close_exec).

    Rule: ignore ticks after the decision; the fill price is that bar's close.
    """
    raise NotImplementedError("TODO(Stage 3): naive fill at the 1-minute bar close")
