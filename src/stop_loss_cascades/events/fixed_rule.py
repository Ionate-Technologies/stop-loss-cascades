"""Fixed-rule trade on a first version of the hardened cost model (PRD Stage 2).

The rule: on a down-break go short (on an up-break go long) with the whole reference
account; cover once price has given back a set share of the continuation so far, or
at the 60-minute horizon. That share is the rule's one parameter.

Costs follow the plan's hardened model at 1-second resolution. An order is sent at the
end of the second in which the signal appears and starts filling in the next second,
which is at least the plan's 250 ms latency. It then walks the tape: each second it
takes at most 10% of the aggressive volume on its own side, at that side's average
price for the second, until it is filled. A taker fee is charged on both orders, a
square-root impact term is added to both, and funding is paid or received at each
funding time while the position is open. Stage 3 replaces the 1-second walk with a
trade-by-trade one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stop_loss_cascades.events.outcomes import BPS
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.events.seconds import SECONDS_PER_DAY, SecondsChunk

HOLD = float("inf")
"""Retracement value meaning "never exit early; cover at the horizon"."""


@dataclass(frozen=True, slots=True)
class Fill:
    """Result of walking the tape for one order."""

    price: float
    """Volume-weighted fill price, NaN if nothing filled."""
    filled_share: float
    """Share of the order filled inside the fill window."""
    done_index: int
    """Second in which the last part filled."""


def tape_walk(
    chunk: SecondsChunk, start: int, quantity: float, sell: bool, params: EventParams
) -> Fill:
    """Fill ``quantity`` from second ``start`` on against same-side aggressive volume.

    A sell fills alongside aggressive sells, a buy alongside aggressive buys, taking
    at most ``participation_cap`` of each second's volume at that second's VWAP.
    """
    stop = min(start + params.fill_window_s, chunk.size)
    if start >= stop or quantity <= 0:
        return Fill(float("nan"), 0.0, start)
    volume = (chunk.sell_volume if sell else chunk.buy_volume)[start:stop]
    notional = (chunk.sell_notional if sell else chunk.buy_notional)[start:stop]
    volume = np.nan_to_num(volume)
    available = np.cumsum(volume * params.participation_cap)
    taken = np.diff(np.minimum(available, quantity), prepend=0.0)
    # an order the tape can complete is complete, whatever the rounding in the sum
    filled = quantity if available[-1] >= quantity else float(taken.sum())
    if filled <= 0:
        return Fill(float("nan"), 0.0, start)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = np.where(volume > 0, np.nan_to_num(notional) / volume, 0.0)
    last = int(np.flatnonzero(taken > 0)[-1])
    return Fill(float((taken * vwap).sum() / filled), filled / quantity, start + last)


def impact_fraction(
    chunk: SecondsChunk, index: int, quantity: float, sigma_bps: float, params: EventParams
) -> float:
    """Square-root impact as a fraction of price: Y x sigma_daily x sqrt(size / ADV).

    ``sigma_daily`` scales the event's 60-minute sigma to 24 hours; ADV is the volume
    traded in the 24 hours before the order.
    """
    start = max(index - SECONDS_PER_DAY, 0)
    adv = float(
        np.nansum(chunk.buy_volume[start:index]) + np.nansum(chunk.sell_volume[start:index])
    )
    if adv <= 0 or not np.isfinite(sigma_bps):
        return float("nan")
    sigma_daily = sigma_bps / BPS * np.sqrt(24.0)
    return float(params.impact_y * sigma_daily * np.sqrt(quantity / adv))


def exit_signal_index(
    chunk: SecondsChunk,
    break_index: int,
    entered_index: int,
    level: float,
    down: bool,
    retracement: float,
    horizon_s: int,
) -> int:
    """Second in which the rule decides to cover.

    For a short: the first second after entry whose high reaches
    ``low_so_far + retracement x (level - low_so_far)``, where ``low_so_far`` is the
    lowest print from the break up to the second before. Otherwise the last second of
    the horizon.
    """
    last = min(break_index + horizon_s - 1, chunk.size - 1)
    if retracement == HOLD or entered_index >= last:
        return last
    window = slice(break_index, last + 1)
    if down:
        prints = np.where(np.isnan(chunk.low_price[window]), np.inf, chunk.low_price[window])
        extreme = np.minimum.accumulate(prints)
        other = np.where(np.isnan(chunk.high_price[window]), -np.inf, chunk.high_price[window])
        trigger = extreme + retracement * (level - extreme)
        hit = other[1:] >= trigger[:-1]
    else:
        prints = np.where(np.isnan(chunk.high_price[window]), -np.inf, chunk.high_price[window])
        extreme = np.maximum.accumulate(prints)
        other = np.where(np.isnan(chunk.low_price[window]), np.inf, chunk.low_price[window])
        trigger = extreme - retracement * (extreme - level)
        hit = other[1:] <= trigger[:-1]
    first_allowed = entered_index - break_index  # seconds after entry only
    hit[: max(first_allowed, 0)] = False
    if not hit.any():
        return last
    return break_index + 1 + int(np.argmax(hit))


def funding_bps(
    funding_times_ms: np.ndarray, funding_rates: np.ndarray, entry_ms: int, exit_ms: int, down: bool
) -> float:
    """Funding received (positive) or paid over ``(entry_ms, exit_ms]``, in bps of notional.

    Longs pay shorts when the rate is positive.
    """
    inside = (funding_times_ms > entry_ms) & (funding_times_ms <= exit_ms)
    total = float(np.sum(funding_rates[inside])) * BPS
    return total if down else -total


def simulate_trade(
    chunk: SecondsChunk,
    break_index: int,
    level: float,
    down: bool,
    sigma_bps: float,
    retracement: float,
    params: EventParams,
    funding_times_ms: np.ndarray,
    funding_rates: np.ndarray,
) -> dict[str, float] | None:
    """Simulate the fixed-rule trade for one event and one retracement setting.

    Returns:
        ``net_bps``, ``gross_bps``, ``fee_bps``, ``impact_bps``, ``funding_bps`` (all in
        bps of the entry notional, scaled by the share actually filled), ``filled_share``,
        ``entry_index`` and ``exit_index``. None if no part of the entry order filled.
    """
    horizon_s = params.primary_horizon_min * 60
    reference = chunk.last_price[break_index]
    if not np.isfinite(reference) or reference <= 0:
        return None
    quantity = params.capital_usd / reference

    entry = tape_walk(chunk, break_index + 1, quantity, sell=down, params=params)
    if entry.filled_share <= 0:
        return None
    held = quantity * entry.filled_share
    signal = exit_signal_index(
        chunk, break_index, entry.done_index, level, down, retracement, horizon_s
    )
    cover = tape_walk(chunk, signal + 1, held, sell=not down, params=params)
    cover_end = min(signal + params.fill_window_s, chunk.size - 1)
    # whatever the walk could not fill is closed at the last price when the window ends
    rest_price = chunk.last_price[cover_end]
    if cover.filled_share >= 1.0:
        exit_price, exit_index = cover.price, cover.done_index
    elif cover.filled_share > 0:
        exit_price = cover.filled_share * cover.price + (1 - cover.filled_share) * rest_price
        exit_index = cover_end
    else:
        exit_price, exit_index = rest_price, cover_end
    if not np.isfinite(exit_price):
        return None

    direction = 1.0 if down else -1.0
    gross = direction * (entry.price - exit_price) / entry.price * BPS
    impact = impact_fraction(chunk, break_index, held, sigma_bps, params)
    impact_cost = 2 * impact * BPS if np.isfinite(impact) else float("nan")
    fee = 2 * params.taker_fee_bps
    funding = funding_bps(
        funding_times_ms,
        funding_rates,
        chunk.ts_of(entry.done_index),
        chunk.ts_of(exit_index),
        down,
    )
    share = entry.filled_share
    return {
        "net_bps": (gross - fee - impact_cost + funding) * share,
        "gross_bps": gross * share,
        "fee_bps": fee * share,
        "impact_bps": impact_cost * share,
        "funding_bps": funding * share,
        "filled_share": share,
        "entry_index": float(entry.done_index),
        "exit_index": float(exit_index),
    }
