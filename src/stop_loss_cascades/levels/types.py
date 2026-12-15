"""Level vocabulary (PRD Stage 1).

Shared names for the five level types, the two sides and the level-table columns.
Every level is computed only from data that closed before the moment it is used,
and every row carries ``available_from`` (UTC epoch milliseconds).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class LevelType(StrEnum):
    """The five watched level types."""

    PREV_DAY = "prev_day"
    PREV_WEEK = "prev_week"
    WEEK_52 = "week_52"
    SWING_4H = "swing_4h"
    ROUND_NUMBER = "round_number"


class Side(StrEnum):
    """Whether a level is a high (resistance) or a low (support)."""

    HIGH = "high"
    LOW = "low"


class BreakDirection(StrEnum):
    """Direction of a break: down through a low, or up through a high."""

    DOWN = "down"
    UP = "up"


COL_SYMBOL = "symbol"
COL_LEVEL_TYPE = "level_type"
COL_SIDE = "side"
COL_PRICE = "price"
COL_AVAILABLE_FROM = "available_from"
COL_VALID_UNTIL = "valid_until"

LEVEL_TABLE_COLUMNS: tuple[str, ...] = (
    COL_SYMBOL,
    COL_LEVEL_TYPE,
    COL_SIDE,
    COL_PRICE,
    COL_AVAILABLE_FROM,
    COL_VALID_UNTIL,
)
"""Columns of the level table. ``available_from`` and ``valid_until`` are UTC epoch
milliseconds; ``valid_until`` is exclusive and null for levels with no fixed expiry."""

ROUND_NUMBER_STEP: dict[str, float] = {
    "BTCUSDT": 1000.0,
    "ETHUSDT": 100.0,
    "SOLUSDT": 10.0,
    "AVAXUSDT": 1.0,
}
"""Round-number spacing per symbol: multiples of 1,000 / 100 / 10 / 1."""


@dataclass(frozen=True, slots=True)
class Level:
    """One watched level, usable from ``available_from`` onwards."""

    symbol: str
    level_type: LevelType
    side: Side
    price: float
    available_from: int
    """UTC epoch milliseconds from which the level may be used."""
