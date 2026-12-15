"""Levels as the backtester sees them (PRD Stage 3, flaw: lookahead_levels).

Hardened, a level comes from the Stage 1 builders, which use closed data only. With the
flaw on, the previous-day high and low are replaced by the current day's final high and
low, visible from 00:00.
"""

from __future__ import annotations

import polars as pl

from stop_loss_cascades.levels.build import (
    DAY_MS,
    LEVEL_TABLE_SCHEMA,
    active_levels,
    build_prev_day_levels,
    build_prev_week_levels,
    build_week_52_levels,
)
from stop_loss_cascades.levels.types import LevelType


def lookahead_day_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Each day's own final high and low, available from that day's start (the flaw)."""
    days = klines.group_by((pl.col("open_time_ms") // DAY_MS * DAY_MS).alias("available_from"))
    table = days.agg(pl.col("high").max(), pl.col("low").min()).unpivot(
        ["high", "low"], index="available_from", variable_name="side", value_name="price"
    )
    return (
        table.with_columns(
            pl.lit(symbol).alias("symbol"),
            pl.lit(LevelType.PREV_DAY.value).alias("level_type"),
            (pl.col("available_from") + DAY_MS).alias("valid_until"),
        )
        .select(list(LEVEL_TABLE_SCHEMA))
        .cast(dict(LEVEL_TABLE_SCHEMA))
    )


class LevelBook:
    """Calendar levels of one symbol, with and without lookahead."""

    def __init__(self, klines: pl.DataFrame, symbol: str) -> None:
        slower = [build_prev_week_levels(klines, symbol), build_week_52_levels(klines, symbol)]
        self._closed = pl.concat([build_prev_day_levels(klines, symbol), *slower])
        self._lookahead = pl.concat([lookahead_day_levels(klines, symbol), *slower])

    def value_at(
        self, level_type: str, side: str, ts_ms: int, *, lookahead: bool = False
    ) -> float | None:
        """Price of the level being watched at ``ts_ms``, or None if there is none.

        Only calendar levels have a single value at a time; swing and round-number
        levels do not.
        """
        calendar = (LevelType.PREV_DAY, LevelType.PREV_WEEK, LevelType.WEEK_52)
        if level_type not in calendar:
            raise ValueError(f"{level_type} has no single value at a time")
        table = active_levels(self._lookahead if lookahead else self._closed, ts_ms)
        rows = table.filter((pl.col("level_type") == level_type) & (pl.col("side") == side))
        if rows.is_empty():
            return None
        return float(rows.sort("available_from")["price"][-1])
