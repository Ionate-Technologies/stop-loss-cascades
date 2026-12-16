"""An order that fills over several decision steps (PRD Stage 4).

`BacktestEngine.submit` walks an order to the end in one call. The RL environment decides
every 15 seconds while a thin market can take minutes to fill an order, so it works the
order in pieces. The pieces add up to exactly what `submit` returns.
"""

from __future__ import annotations

from typing import NamedTuple

from stop_loss_cascades.backtest.costs import MarketState
from stop_loss_cascades.backtest.engine import BacktestEngine, SimOrder
from stop_loss_cascades.backtest.fills import Execution, print_in_window, walk_window
from stop_loss_cascades.backtest.flags import Flaw
from stop_loss_cascades.backtest.tape import Tape


class Part(NamedTuple):
    """One piece of a fill and the costs it adds."""

    ts_ms: int
    signed_quantity: float
    price: float
    """Average price taken from the tape, before impact."""
    fee_usd: float
    impact_usd: float


class WorkingOrder:
    """A `SimOrder` being filled."""

    def __init__(self, engine: BacktestEngine, order: SimOrder, market: MarketState) -> None:
        self.engine, self.order, self.market = engine, order, market
        self.filled = 0.0
        self._from_ms = order.decision_ts_ms + engine.costs.latency_ms
        self._end_ms = self._from_ms + engine.costs.fill_window_ms
        self._notional = 0.0
        self._impact_usd = 0.0
        self.open = order.quantity > 0
        """False once the order is complete or its fill window has passed."""

    def advance(self, tape: Tape, until_ms: int) -> Part | None:
        """Fill against trades before ``until_ms``."""
        if not self.open or until_ms <= self.order.decision_ts_ms:
            return None
        engine, order = self.engine, self.order
        if engine.fills_at_once(order):
            self.open = False
            return self._book(engine.fill_at_once(order, tape))
        end = min(until_ms, self._end_ms)
        if end <= self._from_ms:
            return None
        sell, rest = order.side == "sell", order.quantity - self.filled
        if Flaw.NO_SIZE_SLIPPAGE in engine.flaws:
            done = print_in_window(tape, sell, rest, self._from_ms, end)
        else:
            cap = engine.costs.participation_cap
            done = walk_window(tape, sell, rest, self._from_ms, end, cap)
        self._from_ms = end
        part = self._book(done)
        if order.quantity - self.filled <= 1e-12 * order.quantity or end >= self._end_ms:
            self.open = False
        return part

    def complete(self, tape: Tape) -> list[Part]:
        """Fill to the end of the window, then close the rest at the last price."""
        parts = [self.advance(tape, self._end_ms)]
        rest = self.order.quantity - self.filled
        if rest > 1e-12 * self.order.quantity:
            parts.append(self._book(Execution(tape.price_at(self._end_ms), rest, self._end_ms)))
        self.open = False
        return [p for p in parts if p is not None]

    def _book(self, done: Execution | None) -> Part | None:
        if done is None:
            return None
        self.filled += done.quantity
        self._notional += done.price * done.quantity
        impact = self._notional * self.engine.impact_fraction(self.filled, self.market)
        added, self._impact_usd = impact - self._impact_usd, impact
        sign = 1.0 if self.order.side == "buy" else -1.0
        fee = self.engine.fee_usd(done.price * done.quantity)
        return Part(done.ts_ms, sign * done.quantity, done.price, fee, added)
