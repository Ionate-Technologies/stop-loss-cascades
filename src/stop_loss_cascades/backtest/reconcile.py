"""Walk the engine back to the Stage 2 version of the fixed rule, one change at a time.

Stage 3 must match Stage 2 or explain the difference. Stage 2 worked on the 1-second
table. Three things follow from that, added here in turn:

1. `NEXT_SECOND`: an order starts filling at the next full second, not after 250 ms.
2. `SECOND_SIGNAL`: the exit is checked once per second against the low and high of the
   seconds before, so a fall and a rebound inside one second are not seen in order.
3. `SECOND_PRICES`: fills use each second's average price for the order's side.

The last step is the Stage 2 trade itself, which is what makes the split an explanation.
"""

from __future__ import annotations

from dataclasses import replace
from enum import StrEnum

import numpy as np

from stop_loss_cascades.backtest.costs import CostParams, MarketState
from stop_loss_cascades.backtest.engine import NO_FUNDING, BacktestEngine, Funding, SimOrder
from stop_loss_cascades.backtest.rule import HORIZON_MS, SECOND_MS, RuleTrade, retracement_signal
from stop_loss_cascades.backtest.tape import Tape


class Step(StrEnum):
    """Cumulative changes from the engine towards Stage 2."""

    NEXT_SECOND = "match_next_second"
    SECOND_SIGNAL = "match_second_signal"
    SECOND_PRICES = "match_second_prices"


def one_second_tape(tape: Tape) -> Tape:
    """One print per second and side at that side's average price.

    Each second also gets an empty print at its last price, so the last price is kept.
    """
    parts = []
    for side, sells in ((tape.sells, True), (tape.buys, False)):
        if len(side.ts_ms) == 0:
            continue
        seconds, starts = np.unique(side.ts_ms // SECOND_MS, return_index=True)
        ends = np.append(starts[1:], len(side.ts_ms))
        quantity = side.cum_quantity[ends] - side.cum_quantity[starts]
        notional = side.cum_notional[ends] - side.cum_notional[starts]
        traded = quantity > 0
        parts.append(
            (
                seconds[traded] * SECOND_MS,
                notional[traded] / quantity[traded],
                quantity[traded],
                np.full(int(traded.sum()), sells),
            )
        )
    seconds = np.unique(tape.ts_ms // SECOND_MS)
    closing = np.searchsorted(tape.ts_ms, (seconds + 1) * SECOND_MS, side="left") - 1
    n = len(seconds)
    last = (seconds * SECOND_MS + SECOND_MS - 1, tape.price[closing], np.zeros(n))
    parts.append((*last, np.zeros(n, dtype=bool)))
    ts_ms, price, quantity, is_sell = (np.concatenate(c) for c in zip(*parts, strict=True))
    order = np.argsort(ts_ms, kind="stable")
    return Tape(ts_ms[order], price[order], quantity[order], is_sell[order])


def second_signal(
    tape: Tape,
    second_ms: int,
    entered_ms: int,
    level: float,
    *,
    down: bool,
    retracement: float,
    horizon_ms: int,
) -> int | None:
    """Start of the second in which Stage 2 sees the retracement, or None."""
    part = tape.between(second_ms, second_ms + horizon_ms)
    sign = 1.0 if down else -1.0
    prices = sign * part.price
    n = horizon_ms // SECOND_MS
    where, starts = np.unique((part.ts_ms - second_ms) // SECOND_MS, return_index=True)
    low, high = np.full(n, np.inf), np.full(n, -np.inf)
    low[where] = np.minimum.reduceat(prices, starts)
    high[where] = np.maximum.reduceat(prices, starts)
    extreme = np.minimum.accumulate(low)[:-1]
    hit = high[1:] >= extreme + retracement * (sign * level - extreme)
    hit[: (entered_ms - second_ms) // SECOND_MS] = False
    if not hit.any():
        return None
    return second_ms + (1 + int(np.argmax(hit))) * SECOND_MS


def run_step(
    step: Step,
    costs: CostParams,
    symbol: str,
    tape: Tape,
    second_ms: int,
    level: float,
    *,
    down: bool,
    retracement: float,
    market: MarketState,
    funding: Funding = NO_FUNDING,
    horizon_ms: int = HORIZON_MS,
) -> RuleTrade | None:
    """Trade one break with the changes up to ``step``; ``second_ms`` is the break second."""
    engine = BacktestEngine(replace(costs, latency_ms=0))
    prints = one_second_tape(tape) if step is Step.SECOND_PRICES else tape
    wanted = costs.reference_capital_usd / tape.price_at(second_ms + SECOND_MS - 1)
    side, other = ("sell", "buy") if down else ("buy", "sell")
    entry = engine.submit(SimOrder(symbol, second_ms + SECOND_MS, side, wanted), prints, market)
    if entry is None:
        return None
    cover_at = second_ms + horizon_ms
    if step is Step.NEXT_SECOND:
        found = retracement_signal(
            tape, second_ms, entry.ts_ms, cover_at, level, down=down, retracement=retracement
        )
        signal = found[0] if found else None
    else:
        signal = second_signal(
            tape, second_ms, entry.ts_ms, level,
            down=down, retracement=retracement, horizon_ms=horizon_ms,
        )  # fmt: skip
    if signal is not None:
        cover_at = (signal // SECOND_MS + 1) * SECOND_MS
    cover = engine.submit(
        SimOrder(symbol, cover_at, other, entry.quantity, must_complete=True), prints, market
    )
    assert cover is not None  # a must_complete order always fills
    return RuleTrade(engine.settle([entry, cover], prints, funding), entry.quantity / wanted)
