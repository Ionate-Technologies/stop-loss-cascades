"""Event-driven backtest engine, one engine for naive and hardened modes (PRD Stage 3).

This is a simulator over historical trades. "Order" always means a simulated order inside
the backtester: there is no order-placement code, no exchange client and no API keys.

Each `Flaw` flag switches one behaviour from its hardened form to its naive form:

- LOOKAHEAD_LEVELS: the previous-day level is today's final high/low instead of closed data.
- FILL_AT_TOUCH: an order sent at a price fills at exactly that price, at once.
- NO_SIZE_SLIPPAGE: the whole order fills at one price: no participation cap, no impact.
- NO_COSTS: no taker fees and no funding.
- BAR_CLOSE_EXEC: an order fills at the close of the 1-minute bar it was sent in.
- SURVIVORSHIP: the universe is the coins listed today, on every date.
- OPTIMISTIC_INTRABAR: when stop and target are hit in the same bar the target wins.

Impact is kept apart from the tape price, so the price flaws do not also remove the size
penalty, and each flaw can be measured alone. When several price flaws are on, a touch
fill comes before a bar-close fill, which comes before the first print.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, NamedTuple

import numpy as np

from stop_loss_cascades.backtest.costs import (
    CostParams,
    MarketState,
    funding_payment_usd,
    square_root_impact,
    taker_fee_usd,
)
from stop_loss_cascades.backtest.fills import Execution, first_print, tape_walk
from stop_loss_cascades.backtest.flags import HARDENED, Flaw, FlawSet
from stop_loss_cascades.backtest.levels import LevelBook
from stop_loss_cascades.backtest.tape import BAR_MS, Tape
from stop_loss_cascades.backtest.universe import Universe


@dataclass(frozen=True)
class SimOrder:
    """A simulated market order inside the backtester."""

    symbol: str
    decision_ts_ms: int
    side: Literal["buy", "sell"]
    quantity: float
    """Order size in base units, always positive."""
    trigger_price: float | None = None
    """Price that set the order off (a level, a stop, a target), if any."""
    must_complete: bool = False
    """Close whatever the tape could not fill at the last price when the window ends."""


@dataclass(frozen=True)
class Fill:
    """Result of executing a `SimOrder`."""

    ts_ms: int
    """When the last part filled."""
    side: Literal["buy", "sell"]
    price: float
    """Average price taken from the tape, before impact."""
    quantity: float
    impact_fraction: float
    fee_usd: float

    @property
    def signed_quantity(self) -> float:
        return self.quantity if self.side == "buy" else -self.quantity

    @property
    def notional_usd(self) -> float:
        return self.price * self.quantity

    @property
    def impact_usd(self) -> float:
        return self.notional_usd * self.impact_fraction

    @property
    def effective_price(self) -> float:
        """Price including impact, which always works against the order."""
        sign = 1 if self.side == "buy" else -1
        return self.price * (1 + sign * self.impact_fraction)


@dataclass(frozen=True)
class Funding:
    """Funding history: times (UTC ms, ascending) and rates."""

    ts_ms: np.ndarray
    rate: np.ndarray


NO_FUNDING = Funding(np.array([], dtype=np.int64), np.array([]))


@dataclass(frozen=True)
class BacktestResult:
    """P&L of a run, split by source. Costs are positive; funding received is positive."""

    fills: tuple[Fill, ...]
    gross_usd: float
    fee_usd: float
    impact_usd: float
    funding_usd: float
    capital_usd: float

    @property
    def net_usd(self) -> float:
        return self.gross_usd - self.fee_usd - self.impact_usd + self.funding_usd

    @property
    def net_return_bps(self) -> float:
        """Net P&L in basis points of the reference capital."""
        return self.net_usd / self.capital_usd * 10_000


class StopTargetHit(NamedTuple):
    kind: Literal["stop", "target"]
    ts_ms: int
    price: float


class BacktestEngine:
    """Backtester over historical trades; behaviour depends on the ``flaws`` set."""

    def __init__(
        self,
        costs: CostParams,
        flaws: FlawSet = HARDENED,
        *,
        levels: LevelBook | None = None,
        universe: Universe | None = None,
    ) -> None:
        self.costs = costs
        self.flaws = flaws
        self.levels = levels
        self.universe = universe

    def submit(self, order: SimOrder, tape: Tape, market: MarketState) -> Fill | None:
        """Execute one simulated order against the tape; None if nothing filled.

        An order may fill only in part (see `fills.tape_walk`).
        """
        done = self._execute(order, tape)
        if order.must_complete:
            done = self._complete(order, tape, done)
        if done is None:
            return None
        impact = self.impact_fraction(done.quantity, market)
        fee = self.fee_usd(done.price * done.quantity)
        return Fill(done.ts_ms, order.side, done.price, done.quantity, impact, fee)

    def impact_fraction(self, quantity: float, market: MarketState) -> float:
        """Impact of an order as a fraction of price; zero with NO_SIZE_SLIPPAGE."""
        if Flaw.NO_SIZE_SLIPPAGE in self.flaws:
            return 0.0
        return square_root_impact(quantity, market, self.costs)

    def fee_usd(self, notional_usd: float) -> float:
        """Taker fee on a fill; zero with NO_COSTS."""
        return 0.0 if Flaw.NO_COSTS in self.flaws else taker_fee_usd(notional_usd, self.costs)

    def fills_at_once(self, order: SimOrder) -> bool:
        """Whether a price flaw fills this order in full at its decision time."""
        touch = Flaw.FILL_AT_TOUCH in self.flaws and order.trigger_price is not None
        return touch or Flaw.BAR_CLOSE_EXEC in self.flaws

    def fill_at_once(self, order: SimOrder, tape: Tape) -> Execution | None:
        """The flawed fill: at the trigger price if there is one, else at the bar's close."""
        at = order.decision_ts_ms
        if Flaw.FILL_AT_TOUCH in self.flaws and order.trigger_price is not None:
            return Execution(order.trigger_price, order.quantity, at)
        close = tape.bar_close(at)
        return Execution(close, order.quantity, at) if np.isfinite(close) else None

    def _execute(self, order: SimOrder, tape: Tape) -> Execution | None:
        at = order.decision_ts_ms
        if self.fills_at_once(order):
            return self.fill_at_once(order, tape)
        model = first_print if Flaw.NO_SIZE_SLIPPAGE in self.flaws else tape_walk
        return model(tape, order.side == "sell", order.quantity, at, self.costs)

    def _complete(self, order: SimOrder, tape: Tape, done: Execution | None) -> Execution:
        filled = done.quantity if done else 0.0
        rest = order.quantity - filled
        if done is not None and rest <= 0:
            return done
        end = order.decision_ts_ms + self.costs.latency_ms + self.costs.fill_window_ms
        paid = done.price * filled if done else 0.0
        price = (paid + rest * tape.price_at(end)) / order.quantity
        return Execution(price, order.quantity, end)

    def run(
        self,
        orders: list[SimOrder],
        tape: Tape,
        market: MarketState,
        funding: Funding = NO_FUNDING,
    ) -> BacktestResult:
        """Execute orders in time order and settle the account at the tape's last price."""
        fills: list[Fill] = []
        position = 0.0
        limit = self.costs.reference_capital_usd * self.costs.max_position_multiple
        for order in sorted(orders, key=lambda o: o.decision_ts_ms):
            wanted = position + (order.quantity if order.side == "buy" else -order.quantity)
            value = abs(wanted) * tape.price_at(order.decision_ts_ms)
            if abs(wanted) > abs(position) and value > limit * (1 + 1e-9):
                raise ValueError(f"order exceeds the maximum position of ${limit:,.0f}")
            fill = self.submit(order, tape, market)
            if fill is not None:
                fills.append(fill)
                position += fill.signed_quantity
        return self.settle(fills, tape, funding)

    def settle(
        self, fills: list[Fill], tape: Tape, funding: Funding = NO_FUNDING
    ) -> BacktestResult:
        """P&L of a list of fills; anything still open is marked at the last price."""
        position = sum(f.signed_quantity for f in fills)
        gross = -sum(f.signed_quantity * f.price for f in fills)
        if position:
            gross += position * float(tape.price[-1])
        return BacktestResult(
            fills=tuple(fills),
            gross_usd=gross,
            fee_usd=sum(f.fee_usd for f in fills),
            impact_usd=sum(f.impact_usd for f in fills),
            funding_usd=self._funding_received(fills, tape, funding),
            capital_usd=self.costs.reference_capital_usd,
        )

    def _funding_received(self, fills: list[Fill], tape: Tape, funding: Funding) -> float:
        """Funding on the position held going into each funding time."""
        if Flaw.NO_COSTS in self.flaws or not fills or len(funding.ts_ms) == 0:
            return 0.0
        first = min(f.ts_ms for f in fills)
        lo = int(np.searchsorted(funding.ts_ms, first, side="right"))
        hi = int(np.searchsorted(funding.ts_ms, tape.ts_ms[-1], side="right"))
        paid = 0.0
        for at, rate in zip(funding.ts_ms[lo:hi], funding.rate[lo:hi], strict=True):
            held = sum(f.signed_quantity for f in fills if f.ts_ms < at)
            paid += funding_payment_usd(held * tape.price_at(int(at)), float(rate))
        return -paid

    def resolve_stop_target(
        self,
        tape: Tape,
        after_ms: int,
        until_ms: int,
        *,
        position: float,
        stop_price: float,
        target_price: float,
    ) -> StopTargetHit | None:
        """Which of stop and target is hit first in ``(after_ms, until_ms]``, if either.

        Hardened: the first print at or beyond either price. With OPTIMISTIC_INTRABAR the
        target wins whenever both are hit inside the same 1-minute bar, even if the bar
        ends after ``until_ms``: the flaw judges whole bars.
        """
        flawed = Flaw.OPTIMISTIC_INTRABAR in self.flaws
        bar_end = (until_ms // BAR_MS + 1) * BAR_MS
        part = tape.between(after_ms + 1, bar_end if flawed else until_ms + 1)
        if position > 0:
            stopped, reached = part.price <= stop_price, part.price >= target_price
        else:
            stopped, reached = part.price >= stop_price, part.price <= target_price
        any_hit = stopped | reached
        if not any_hit.any():
            return None
        first = int(np.argmax(any_hit))
        if part.ts_ms[first] > until_ms:
            return None
        if flawed:
            same_bar = part.ts_ms // BAR_MS == part.ts_ms[first] // BAR_MS
            in_bar = reached & same_bar
            if in_bar.any():
                return StopTargetHit("target", int(part.ts_ms[np.argmax(in_bar)]), target_price)
        if stopped[first]:
            return StopTargetHit("stop", int(part.ts_ms[first]), stop_price)
        return StopTargetHit("target", int(part.ts_ms[first]), target_price)

    def universe_as_of(self, on: date) -> list[str]:
        """Symbols tradable on a date; with SURVIVORSHIP, the coins listed today."""
        if self.universe is None:
            raise ValueError("this engine was built without a universe")
        if Flaw.SURVIVORSHIP in self.flaws:
            return self.universe.survivors()
        return self.universe.as_of(on)

    def level_value_at(self, level_type: str, side: str, ts_ms: int) -> float | None:
        """A calendar level's value at a time; LOOKAHEAD_LEVELS uses today's final extreme."""
        if self.levels is None:
            raise ValueError("this engine was built without levels")
        return self.levels.value_at(
            level_type, side, ts_ms, lookahead=Flaw.LOOKAHEAD_LEVELS in self.flaws
        )
