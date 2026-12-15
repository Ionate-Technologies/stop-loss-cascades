"""Fill models of the backtester (PRD Stage 3).

Each returns the price before impact, the quantity filled and the time, or None when
nothing filled. Hardened: `tape_walk`. Naive: `first_print` (any size at one price);
the exact trigger price and the bar close need no model and live in the engine.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from stop_loss_cascades.backtest.costs import CostParams
from stop_loss_cascades.backtest.tape import Tape


class Execution(NamedTuple):
    price: float
    quantity: float
    ts_ms: int


def _window(tape: Tape, sell: bool, decision_ts_ms: int, costs: CostParams):
    """The order's own side of the tape and the index range it may fill against."""
    side = tape.sells if sell else tape.buys
    start = decision_ts_ms + costs.latency_ms
    lo, hi = np.searchsorted(side.ts_ms, (start, start + costs.fill_window_ms), side="left")
    return side, int(lo), int(hi)


def tape_walk(
    tape: Tape, sell: bool, quantity: float, decision_ts_ms: int, costs: CostParams
) -> Execution | None:
    """Walk the tape after latency, taking at most the participation cap of each trade.

    A sell fills alongside aggressive sells, a buy alongside aggressive buys, at their
    volume-weighted price. What is left when the fill window ends stays unfilled.
    """
    side, lo, hi = _window(tape, sell, decision_ts_ms, costs)
    if lo >= hi or quantity <= 0:
        return None
    base = side.cum_quantity[lo]
    target = base + quantity / costs.participation_cap
    if target > side.cum_quantity[hi]:
        volume = side.cum_quantity[hi] - base
        notional = side.cum_notional[hi] - side.cum_notional[lo]
        filled, last = volume * costs.participation_cap, hi - 1
    else:
        last = int(np.searchsorted(side.cum_quantity, target, side="left")) - 1
        last = max(last, lo)
        volume, filled = quantity / costs.participation_cap, quantity
        whole = side.cum_quantity[last] - base
        notional = side.cum_notional[last] - side.cum_notional[lo]
        notional += (volume - whole) * side.price[last]
    if volume <= 0:
        return None
    return Execution(float(notional / volume), float(filled), int(side.ts_ms[last]))


def first_print(
    tape: Tape, sell: bool, quantity: float, decision_ts_ms: int, costs: CostParams
) -> Execution | None:
    """Fill the whole order at the first same-side print after latency (no_size_slippage)."""
    side, lo, hi = _window(tape, sell, decision_ts_ms, costs)
    if lo >= hi:
        return None
    return Execution(float(side.price[lo]), quantity, int(side.ts_ms[lo]))
