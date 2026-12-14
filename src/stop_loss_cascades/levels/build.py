"""Level construction (PRD Stage 1).

One builder per level type from 1m klines, plus ``build_level_table`` and
``levels_as_of``. Availability rules: previous day high/low from 00:00 UTC; previous
ISO week high/low from Monday 00:00 UTC; 52-week high/low (365 days ending at the
previous day's close) from 00:00 UTC; swing high/low (4h bar that is the extreme of
the 5 bars on each side) once the 5th bar after it closes (20 hours later); round
numbers always. A level's value at time t must be identical when computed on data
truncated at t.
"""

from __future__ import annotations

import polars as pl


def build_prev_day_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Previous day high/low (PDH/PDL).

    High and low of the previous UTC day from 1m klines; ``available_from`` is
    00:00 UTC of the following day.

    Returns:
        Level table rows (see ``levels.types.LEVEL_TABLE_COLUMNS``).
    """
    raise NotImplementedError("TODO(Stage 1): previous-day high/low, available 00:00 UTC")


def build_prev_week_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Previous week high/low (PWH/PWL).

    High and low of the previous ISO week; ``available_from`` is Monday 00:00 UTC.
    """
    raise NotImplementedError("TODO(Stage 1): previous ISO-week high/low, available Monday 00:00")


def build_week_52_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """52-week high/low.

    High and low over the 365 days ending at the previous day's close;
    ``available_from`` is 00:00 UTC each day. Needs the 2021 seed klines.
    """
    raise NotImplementedError("TODO(Stage 1): 365-day high/low ending previous close")


def build_swing_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Swing high/low on 4h bars.

    A 4h bar whose high (low) is the highest (lowest) of the 5 bars on each side;
    ``available_from`` is when the 5th bar after it closes (20 hours later).
    """
    raise NotImplementedError("TODO(Stage 1): 4h swing highs/lows, available 20 h later")


def build_round_number_levels(
    klines: pl.DataFrame, symbol: str, price_range: tuple[float, float] | None = None
) -> pl.DataFrame:
    """Round-number levels.

    Multiples of 1,000 (BTC), 100 (ETH), 10 (SOL) and 1 (AVAX) across the price range
    seen in the klines (or ``price_range``); always available.
    """
    raise NotImplementedError("TODO(Stage 1): round-number levels per symbol step")


def build_level_table(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Build the full level table for one symbol: every type, each with ``available_from``.

    Args:
        klines: 1m klines with ``open_time_ms``, ``open``, ``high``, ``low``,
            ``close``, ``close_time_ms`` (UTC ms).
        symbol: Perpetual symbol.

    Returns:
        Concatenation of the five builders. Must satisfy the lookahead rule: rows
        available at t are identical when klines are truncated at t.
    """
    raise NotImplementedError("TODO(Stage 1): concatenate all level builders into one table")


def levels_as_of(levels: pl.DataFrame, ts: int) -> pl.DataFrame:
    """Return only the levels usable at ``ts``.

    Args:
        levels: A level table.
        ts: UTC epoch milliseconds.

    Returns:
        Rows with ``available_from <= ts``.
    """
    raise NotImplementedError("TODO(Stage 1): filter level table to available_from <= ts")
