"""The fixed rule on the backtest engine (PRD Stage 3).

On a down-break go short (on an up-break go long) with the whole reference account. Cover
once price has given back a set share of the continuation so far, or after 60 minutes.
Stage 2 ran this on the 1-second table; here every decision and fill is on the trade tape.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from stop_loss_cascades.backtest.costs import CostParams, MarketState
from stop_loss_cascades.backtest.engine import (
    NO_FUNDING,
    BacktestEngine,
    BacktestResult,
    Funding,
    SimOrder,
)
from stop_loss_cascades.backtest.flags import HARDENED, NAIVE, Flaw, FlawSet, single_flaw
from stop_loss_cascades.backtest.tape import Tape

if TYPE_CHECKING:
    from stop_loss_cascades.config import CostsConfig

HORIZON_MS = 3_600_000
SECOND_MS = 1_000
_SCAN = 4_096

RULE_FLAWS = (Flaw.FILL_AT_TOUCH, Flaw.NO_SIZE_SLIPPAGE, Flaw.NO_COSTS, Flaw.BAR_CLOSE_EXEC)
"""The flaws this rule can meet. It reads no level after the break, has no stop and target
pair, and trades only assets still listed, so the other three cannot change it."""


@dataclass(frozen=True)
class Scenario:
    """One setting of the engine to run the rule under."""

    name: str
    costs: CostParams
    flaws: FlawSet = HARDENED


def scenarios(config: CostsConfig) -> list[Scenario]:
    """The hardened run, the plan's cost sensitivities and the flaws the rule can meet."""
    base = CostParams.from_config(config)
    out = [Scenario("hardened", base)]
    out += [
        Scenario(f"fee_x{m:g}", replace(base, taker_fee_bps=base.taker_fee_bps * m))
        for m in config.sensitivity.fee_multipliers
    ]
    out += [
        Scenario(f"latency_{ms}ms", replace(base, latency_ms=ms))
        for ms in config.sensitivity.latency_ms
    ]
    out += [
        Scenario(f"impact_y{y:g}", replace(base, impact_y=y)) for y in config.sensitivity.impact_y
    ]
    out += [Scenario(flaw.value, base, single_flaw(flaw)) for flaw in RULE_FLAWS]
    return [*out, Scenario("naive", base, NAIVE)]


def break_time(tape: Tape, second_ms: int, level: float, *, down: bool, buffer: float) -> int:
    """Time of the print that made the break, inside the second the event table gives."""
    part = tape.between(second_ms, second_ms + SECOND_MS)
    beyond = part.price <= level * (1 - buffer) if down else part.price >= level * (1 + buffer)
    if not beyond.any():
        raise ValueError(f"no print beyond {level:g} in the second starting {second_ms}")
    return int(part.ts_ms[np.argmax(beyond)])


def retracement_signal(
    tape: Tape,
    break_ms: int,
    after_ms: int,
    until_ms: int,
    level: float,
    *,
    down: bool,
    retracement: float,
) -> tuple[int, float] | None:
    """First print after ``after_ms`` that gives back ``retracement`` of the move so far.

    The move is measured from the level to the most extreme print since the break, not
    counting the print being tested.

    Returns:
        Time of that print and the trigger price it reached, or None before ``until_ms``.
    """
    sign = 1.0 if down else -1.0
    position, end = (int(i) for i in np.searchsorted(tape.ts_ms, (break_ms, until_ms), side="left"))
    extreme, size = np.inf, _SCAN
    while position < end:
        stop = min(position + size, end)
        prices = sign * tape.price[position:stop]
        running = np.minimum.accumulate(np.concatenate(([extreme], prices)))
        before = running[:-1]
        with np.errstate(invalid="ignore"):
            trigger = before + retracement * (sign * level - before)
            hit = (prices >= trigger) & (tape.ts_ms[position:stop] > after_ms)
        if hit.any():
            k = int(np.argmax(hit))
            return int(tape.ts_ms[position + k]), float(sign * trigger[k])
        extreme, position, size = running[-1], stop, size * 2
    return None


@dataclass(frozen=True)
class RuleTrade:
    """One round trip of the rule."""

    result: BacktestResult
    filled_share: float


def run_rule(
    engine: BacktestEngine,
    symbol: str,
    tape: Tape,
    break_ms: int,
    level: float,
    *,
    down: bool,
    retracement: float,
    market: MarketState,
    funding: Funding = NO_FUNDING,
    horizon_ms: int = HORIZON_MS,
) -> RuleTrade | None:
    """Trade one break; None if no part of the entry filled."""
    wanted = engine.costs.reference_capital_usd / tape.price_at(break_ms)
    entry = engine.submit(
        SimOrder(symbol, break_ms, "sell" if down else "buy", wanted, trigger_price=level),
        tape,
        market,
    )
    if entry is None:
        return None
    until = break_ms + horizon_ms
    signal = retracement_signal(
        tape, break_ms, entry.ts_ms, until, level, down=down, retracement=retracement
    )
    at, trigger = signal if signal else (max(until, entry.ts_ms), None)
    cover = engine.submit(
        SimOrder(symbol, at, "buy" if down else "sell", entry.quantity, trigger, True), tape, market
    )
    assert cover is not None  # a must_complete order always fills
    return RuleTrade(engine.settle([entry, cover], tape, funding), entry.quantity / wanted)
