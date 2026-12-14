"""Event-driven backtest engine, one engine for naive and hardened modes (PRD Stage 3).

This is a simulator over historical trades. "Order" always means a simulated order inside
the backtester: there is no order-placement code, no exchange client and no API keys.

The engine replays the 1-second and trade tables and applies the latency, tape-walk fill,
impact add-on, fees and funding from the cost model. Each `Flaw` flag switches one
behaviour from its hardened form to its naive form:

- LOOKAHEAD_LEVELS: levels use the day's final high/low instead of data closed before use.
- FILL_AT_TOUCH: fills at the exact level price instead of a tape walk after latency.
- NO_SIZE_SLIPPAGE: fill price ignores order size (no participation cap, no impact).
- NO_COSTS: no taker fees and no funding.
- BAR_CLOSE_EXEC: executes at the 1-minute bar close instead of the ticks after latency.
- SURVIVORSHIP: universe is the coins listed today instead of the universe as of each date.
- OPTIMISTIC_INTRABAR: when stop and target share a bar the target wins instead of tick order.

Stage 3 acceptance rule: every flaw proof test passes in hardened mode and fails in its
flaw mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Literal

from stop_loss_cascades.backtest.flags import HARDENED, FlawSet

if TYPE_CHECKING:
    import polars as pl

    from stop_loss_cascades.backtest.costs import CostParams


@dataclass(frozen=True)
class SimOrder:
    """A simulated market order inside the backtester."""

    symbol: str
    decision_ts_ms: int
    side: Literal["buy", "sell"]
    notional_usd: float


@dataclass(frozen=True)
class Fill:
    """Result of executing a `SimOrder`."""

    ts_ms: int
    price: float
    quantity: float
    fee_usd: float
    slippage_bps: float


@dataclass(frozen=True)
class BacktestResult:
    """Output of a backtest run."""

    fills: tuple[Fill, ...]
    net_return_bps: float
    gross_pnl_usd: float
    costs_usd: float


class BacktestEngine:
    """Backtester over historical trades; behaviour depends on the `flaws` set."""

    def __init__(self, costs: CostParams, flaws: FlawSet = HARDENED) -> None:
        self.costs = costs
        self.flaws = flaws

    def run(
        self,
        orders: list[SimOrder],
        trades: pl.DataFrame,
        bars: pl.DataFrame | None = None,
    ) -> BacktestResult:
        """Replay simulated orders over the tape and return fills, costs and returns.

        Rule: event-driven over the 1-second and trade tables; apply every flag in
        `self.flaws` as documented in the module docstring.
        """
        raise NotImplementedError("TODO(Stage 3): event-driven replay of simulated orders")

    def submit(self, order: SimOrder, tape: pl.DataFrame) -> Fill:
        """Execute one simulated order against the tape.

        Rule: hardened = tape-walk fill after 250 ms latency, at most 10% of aggressive
        volume, plus square-root impact and taker fee. FILL_AT_TOUCH, NO_SIZE_SLIPPAGE,
        NO_COSTS and BAR_CLOSE_EXEC each replace the matching part with its naive form.
        """
        raise NotImplementedError("TODO(Stage 3): execute one simulated order against the tape")

    def resolve_stop_target(
        self,
        bar: pl.DataFrame,
        ticks: pl.DataFrame,
        stop_price: float,
        target_price: float,
    ) -> Literal["stop", "target", "none"]:
        """Decide which of stop and target is hit first inside one bar.

        Rule: hardened resolves from tick order (the first print at or beyond either price
        wins). With OPTIMISTIC_INTRABAR, if both fall inside the bar the target is assumed
        hit first.
        """
        raise NotImplementedError("TODO(Stage 3): stop versus target order from ticks")

    def universe_as_of(self, on: date) -> list[str]:
        """Return the symbols tradable on a date.

        Rule: hardened = universe as of that date, including perpetuals delisted later.
        With SURVIVORSHIP the universe is the coins listed today, for every date.
        """
        raise NotImplementedError("TODO(Stage 3): survivorship-aware universe as of a date")

    def level_value_at(self, level_type: str, symbol: str, ts_ms: int) -> float:
        """Return a level's value at a timestamp.

        Rule: hardened = computed only from data closed before `ts_ms`. With
        LOOKAHEAD_LEVELS the day's final high/low is used intraday.
        """
        raise NotImplementedError("TODO(Stage 3): level value as seen at a timestamp")
