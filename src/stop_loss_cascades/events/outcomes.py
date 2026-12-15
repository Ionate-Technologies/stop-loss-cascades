"""Outcome measures and labels (PRD Stage 2).

For a down-break (mirrored for up-breaks), in basis points of the level price:
continuation C = level minus the lowest trade within the horizon; time to extreme =
minutes from the break to that low; retracement = share of C recovered by the end of
the horizon; sigma = realised volatility of 1-minute returns over the 60 minutes
before the break, scaled to 60 minutes. Primary horizon 60 minutes; sensitivity
5, 15 and 240. Labels: cascade, reversal, ambiguous.

Two continuations are reported. ``c_bps`` is the plan's measure, from the level. It
is at least 5 bps for every event by construction, because a break is only counted
0.05% beyond the level. ``c_entry_bps`` is measured from the price at the moment
itself (the break threshold for an event, the last price for a control moment), so
events and controls start from the same footing. The event-versus-control comparison
uses ``c_entry_bps``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.events.seconds import (
    SecondsChunk,
    forward_max,
    forward_min,
    invalid_count_prefix,
    window_is_valid,
)
from stop_loss_cascades.levels.types import BreakDirection

PRIMARY_HORIZON_MINUTES = 60
SENSITIVITY_HORIZONS_MINUTES: tuple[int, ...] = (5, 15, 240)
BPS = 10_000.0


class Label(StrEnum):
    """Classifier labels; ambiguous events are excluded from training."""

    CASCADE = "cascade"
    REVERSAL = "reversal"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class Outcome:
    """Outcome measures for one event at one horizon."""

    continuation_bps: float
    time_to_extreme_min: float
    retracement: float
    sigma_bps: float


def compute_sigma(one_minute_returns: np.ndarray) -> float:
    """Realised volatility of 1-minute returns over the 60 minutes before the break.

    Returns:
        Volatility scaled to 60 minutes (sigma unit), in basis points.
    """
    returns = np.asarray(one_minute_returns, dtype=float)
    return float(np.std(returns, ddof=1) * np.sqrt(len(returns)) * BPS)


def sigma_at(chunk: SecondsChunk, indices: np.ndarray, window_min: int) -> np.ndarray:
    """Sigma (bps, scaled to the window) just before each index.

    Uses the last price at one-minute steps over the ``window_min`` minutes ending at
    the second before each index. NaN where any of those prices is missing.
    """
    indices = np.asarray(indices, dtype=np.int64)
    offsets = np.arange(window_min, -1, -1) * 60 + 1  # 60 min ago ... 1 second ago
    positions = indices[:, None] - offsets[None, :]
    inside = (positions >= 0).all(axis=1)
    prices = chunk.last_price[np.clip(positions, 0, chunk.size - 1)]
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = np.diff(np.log(prices), axis=1)
        sigma = np.std(returns, axis=1, ddof=1) * np.sqrt(window_min) * BPS
    sigma[~inside] = np.nan
    return sigma


def lookback_move_bps(
    chunk: SecondsChunk, indices: np.ndarray, reference: np.ndarray, window_s: int
) -> np.ndarray:
    """Move in bps from the last price ``window_s`` seconds earlier to ``reference``."""
    indices = np.asarray(indices, dtype=np.int64)
    earlier = indices - window_s - 1
    past = np.where(earlier >= 0, chunk.last_price[np.clip(earlier, 0, chunk.size - 1)], np.nan)
    return (np.asarray(reference, dtype=float) / past - 1.0) * BPS


class ForwardExtremes:
    """Lowest and highest print over each horizon, starting at every second."""

    def __init__(self, chunk: SecondsChunk, horizons_min: tuple[int, ...]) -> None:
        self.chunk = chunk
        self.prefix = invalid_count_prefix(chunk.valid)
        self.low = {h: forward_min(chunk.low_price, h * 60) for h in horizons_min}
        self.high = {h: forward_max(chunk.high_price, h * 60) for h in horizons_min}

    def measure(
        self,
        indices: np.ndarray,
        down: np.ndarray,
        level: np.ndarray,
        entry: np.ndarray,
        horizon_min: int,
        lookback_s: int,
    ) -> dict[str, np.ndarray]:
        """Outcome measures at one horizon for moments at ``indices``.

        Args:
            indices: Position of each moment in the chunk.
            down: True for a down-break (continuation is downward).
            level: Reference price for the plan's measure (the level).
            entry: Reference price for the like-for-like measure.
            horizon_min: Horizon in minutes; the window is ``[index, index + horizon)``.
            lookback_s: Seconds before the moment that must also be valid data.

        Returns:
            ``c_bps``, ``c_entry_bps``, ``retracement``, ``end_price``, ``extreme`` and
            ``valid`` (False where the window leaves the chunk or touches an invalid
            day; the other values are then NaN).
        """
        chunk = self.chunk
        indices = np.asarray(indices, dtype=np.int64)
        span = horizon_min * 60
        valid = window_is_valid(self.prefix, indices - lookback_s, indices + span)
        at = np.clip(indices, 0, chunk.size - 1)
        end_at = np.clip(indices + span - 1, 0, chunk.size - 1)
        extreme = np.where(down, self.low[horizon_min][at], self.high[horizon_min][at])
        end_price = chunk.last_price[end_at]
        sign = np.where(down, 1.0, -1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            c_bps = sign * (level - extreme) / level * BPS
            c_entry_bps = sign * (entry - extreme) / entry * BPS
            retracement = (end_price - extreme) / (level - extreme)
        out = {
            "c_bps": c_bps,
            "c_entry_bps": c_entry_bps,
            "retracement": retracement,
            "end_price": end_price,
            "extreme": extreme,
        }
        bad = ~valid | ~np.isfinite(extreme)
        for values in out.values():
            values[bad] = np.nan
        out["valid"] = ~bad
        return out


def time_to_extreme_min(chunk: SecondsChunk, index: int, down: bool, horizon_min: int) -> float:
    """Minutes from the moment to the first second that prints the horizon's extreme."""
    window = slice(index, index + horizon_min * 60)
    if down:
        prints = np.where(np.isnan(chunk.low_price[window]), np.inf, chunk.low_price[window])
        offset = int(np.argmin(prints))
    else:
        prints = np.where(np.isnan(chunk.high_price[window]), -np.inf, chunk.high_price[window])
        offset = int(np.argmax(prints))
    return offset / 60.0


def assign_labels(
    c_bps: np.ndarray,
    sigma_bps: np.ndarray,
    still_beyond: np.ndarray,
    back_through: np.ndarray,
    params: EventParams,
) -> np.ndarray:
    """Label each event from its primary-horizon outcome.

    Cascade: C >= 1.0 sigma and price at the horizon is still beyond the level.
    Reversal: price trades back through the level within 15 minutes and C < 0.5 sigma.
    Ambiguous: everything else.

    Args:
        c_bps: Continuation from the level at the primary horizon.
        sigma_bps: The event's sigma.
        still_beyond: Price at the horizon is still beyond the level.
        back_through: Price traded back through the level within the reversal window.
    """
    in_sigma = c_bps / sigma_bps
    cascade = (in_sigma >= params.cascade_min_sigma) & still_beyond
    reversal = back_through & (in_sigma < params.reversal_max_sigma)
    labels = np.full(len(c_bps), Label.AMBIGUOUS.value, dtype=object)
    labels[reversal] = Label.REVERSAL.value
    labels[cascade] = Label.CASCADE.value
    return labels


def back_through_level(
    chunk: SecondsChunk, indices: np.ndarray, down: np.ndarray, level: np.ndarray, within_min: int
) -> np.ndarray:
    """True where price trades back to the level in the ``within_min`` minutes after."""
    span = within_min * 60
    after = np.clip(np.asarray(indices, dtype=np.int64) + 1, 0, chunk.size - 1)
    highest = forward_max(chunk.high_price, span)[after]
    lowest = forward_min(chunk.low_price, span)[after]
    return np.where(down, highest >= level, lowest <= level)


def is_down(directions: list[str]) -> np.ndarray:
    return np.array([d == BreakDirection.DOWN.value for d in directions], dtype=bool)
