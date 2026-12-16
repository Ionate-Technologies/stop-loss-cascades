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


def walk_window(
    tape: Tape, sell: bool, quantity: float, start_ms: int, end_ms: int, cap: float
) -> Execution | None:
    """Fill alongside the order's own side of the tape in ``[start_ms, end_ms)``.

    At most ``cap`` of each trade is taken, at the volume-weighted price. What the window
    cannot fill is left. Two windows that meet give the same parts as one over both.
    """
    side = tape.sells if sell else tape.buys
    lo, hi = (int(i) for i in np.searchsorted(side.ts_ms, (start_ms, end_ms), side="left"))
    if lo >= hi or quantity <= 0:
        return None
    base = side.cum_quantity[lo]
    target = base + quantity / cap
    if target > side.cum_quantity[hi]:
        volume = side.cum_quantity[hi] - base
        notional = side.cum_notional[hi] - side.cum_notional[lo]
        filled, last = volume * cap, hi - 1
    else:
        last = int(np.searchsorted(side.cum_quantity, target, side="left")) - 1
        last = max(last, lo)
        volume, filled = quantity / cap, quantity
        whole = side.cum_quantity[last] - base
        notional = side.cum_notional[last] - side.cum_notional[lo]
        notional += (volume - whole) * side.price[last]
    if volume <= 0:
        return None
    return Execution(float(notional / volume), float(filled), int(side.ts_ms[last]))


def print_in_window(
    tape: Tape, sell: bool, quantity: float, start_ms: int, end_ms: int
) -> Execution | None:
    """Fill the whole order at the first same-side print in ``[start_ms, end_ms)``."""
    side = tape.sells if sell else tape.buys
    lo, hi = (int(i) for i in np.searchsorted(side.ts_ms, (start_ms, end_ms), side="left"))
    if lo >= hi:
        return None
    return Execution(float(side.price[lo]), quantity, int(side.ts_ms[lo]))


def tape_walk(
    tape: Tape, sell: bool, quantity: float, decision_ts_ms: int, costs: CostParams
) -> Execution | None:
    """Walk the tape after latency until the fill window ends (hardened)."""
    start = decision_ts_ms + costs.latency_ms
    end = start + costs.fill_window_ms
    return walk_window(tape, sell, quantity, start, end, costs.participation_cap)


def first_print(
    tape: Tape, sell: bool, quantity: float, decision_ts_ms: int, costs: CostParams
) -> Execution | None:
    """Fill the whole order at the first same-side print after latency (no_size_slippage)."""
    start = decision_ts_ms + costs.latency_ms
    return print_in_window(tape, sell, quantity, start, start + costs.fill_window_ms)
