"""Level construction (PRD Stage 1).

One builder per level type from 1m klines, plus ``build_level_table`` and
``levels_as_of``. Availability rules: previous day high/low from 00:00 UTC; previous
ISO week high/low from Monday 00:00 UTC; 52-week high/low (365 days ending at the
previous day's close) from 00:00 UTC; swing high/low (4h bar that is the extreme of
the 5 bars on each side) once the 5th bar after it closes (20 hours later); round
numbers always. A level's value at time t must be identical when computed on data
truncated at t.

How the lookahead rule is kept. A period (day, week, 4h bar) is used only once the
klines confirm it has closed: there is a kline whose close time is at or after the
period's last millisecond. The level becomes available one millisecond after that
kline closes, which is exactly the period boundary when no minute is missing, and
later when the tape has a hole there. A period is also used only if the klines reach
back to its start, so a half-covered first day or week never yields a level.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from stop_loss_cascades.levels.types import (
    COL_AVAILABLE_FROM,
    COL_LEVEL_TYPE,
    COL_PRICE,
    COL_SIDE,
    COL_SYMBOL,
    COL_VALID_UNTIL,
    LEVEL_TABLE_COLUMNS,
    ROUND_NUMBER_STEP,
    LevelType,
    Side,
)

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
WEEK_MS = 7 * DAY_MS
BAR_4H_MS = 4 * HOUR_MS
MONDAY_OFFSET_MS = 4 * DAY_MS
"""1970-01-05 was a Monday, so ISO weeks start at this offset from the epoch."""

WEEK_52_DAYS = 365
SWING_BARS_EACH_SIDE = 5
ROUND_NUMBER_MAX_MULTIPLE = 1000

LEVEL_TABLE_SCHEMA: dict[str, pl.DataType] = {
    COL_SYMBOL: pl.String(),
    COL_LEVEL_TYPE: pl.String(),
    COL_SIDE: pl.String(),
    COL_PRICE: pl.Float64(),
    COL_AVAILABLE_FROM: pl.Int64(),
    COL_VALID_UNTIL: pl.Int64(),
}


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=LEVEL_TABLE_SCHEMA)


def _closed_periods(klines: pl.DataFrame, period_ms: int, offset_ms: int = 0) -> pl.DataFrame:
    """High and low of every fully covered, confirmed-closed period.

    Returns:
        Frame sorted by ``idx`` with ``idx`` (period number), ``start_ms``, ``end_ms``
        (exclusive), ``high``, ``low`` and ``confirmed_ms``: the moment the klines
        show the period has closed.
    """
    if klines.is_empty():
        return pl.DataFrame(
            schema={
                "idx": pl.Int64,
                "start_ms": pl.Int64,
                "end_ms": pl.Int64,
                "high": pl.Float64,
                "low": pl.Float64,
                "confirmed_ms": pl.Int64,
            }
        )
    data_start = klines["open_time_ms"].min()
    periods = (
        klines.group_by(((pl.col("open_time_ms") - offset_ms) // period_ms).alias("idx"))
        .agg(pl.col("high").max(), pl.col("low").min())
        .with_columns((pl.col("idx") * period_ms + offset_ms).alias("start_ms"))
        .with_columns((pl.col("start_ms") + period_ms).alias("end_ms"))
        .sort("idx")
    )
    # The first kline closing at or after a period's last millisecond confirms it.
    closes = klines.select(pl.col("close_time_ms").alias("confirm_close")).sort("confirm_close")
    periods = (
        periods.with_columns((pl.col("end_ms") - 1).alias("last_ms"))
        .sort("last_ms")
        .join_asof(closes, left_on="last_ms", right_on="confirm_close", strategy="forward")
        .filter(pl.col("confirm_close").is_not_null() & (pl.col("start_ms") >= data_start))
        .with_columns((pl.col("confirm_close") + 1).alias("confirmed_ms"))
        .sort("idx")
    )
    return periods.select("idx", "start_ms", "end_ms", "high", "low", "confirmed_ms")


def _rows(
    symbol: str,
    level_type: LevelType,
    high: pl.Series | None,
    low: pl.Series | None,
    available_from: pl.Series,
    valid_until: pl.Series | None,
) -> pl.DataFrame:
    """Stack high and low prices into level-table rows."""
    frames = []
    for side, prices in ((Side.HIGH, high), (Side.LOW, low)):
        if prices is None or len(prices) == 0:
            continue
        frames.append(
            pl.DataFrame(
                {
                    COL_SYMBOL: [symbol] * len(prices),
                    COL_LEVEL_TYPE: [level_type.value] * len(prices),
                    COL_SIDE: [side.value] * len(prices),
                    COL_PRICE: prices.cast(pl.Float64),
                    COL_AVAILABLE_FROM: available_from.cast(pl.Int64),
                    COL_VALID_UNTIL: (
                        valid_until.cast(pl.Int64)
                        if valid_until is not None
                        else pl.Series([None] * len(prices), dtype=pl.Int64)
                    ),
                },
                schema=LEVEL_TABLE_SCHEMA,
            )
        )
    return pl.concat(frames) if frames else _empty()


def build_prev_day_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Previous day high/low (PDH/PDL).

    High and low of the previous UTC day from 1m klines; ``available_from`` is
    00:00 UTC of the following day and the level is watched for that day.

    Returns:
        Level table rows (see ``levels.types.LEVEL_TABLE_COLUMNS``).
    """
    days = _closed_periods(klines, DAY_MS)
    return _rows(
        symbol,
        LevelType.PREV_DAY,
        days["high"],
        days["low"],
        days["confirmed_ms"],
        days["end_ms"] + DAY_MS,
    )


def build_prev_week_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Previous week high/low (PWH/PWL).

    High and low of the previous ISO week; ``available_from`` is Monday 00:00 UTC
    and the level is watched for that week.
    """
    weeks = _closed_periods(klines, WEEK_MS, MONDAY_OFFSET_MS)
    return _rows(
        symbol,
        LevelType.PREV_WEEK,
        weeks["high"],
        weeks["low"],
        weeks["confirmed_ms"],
        weeks["end_ms"] + WEEK_MS,
    )


def build_week_52_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """52-week high/low.

    High and low over the 365 days ending at the previous day's close;
    ``available_from`` is 00:00 UTC each day and the level is watched for that day.
    Needs the 2021 seed klines: a day gets a level only when the klines reach back
    the full 365 days.
    """
    days = _closed_periods(klines, DAY_MS)
    if days.is_empty():
        return _empty()
    first_idx, last_idx = int(days["idx"][0]), int(days["idx"][-1])
    span = last_idx - first_idx + 1
    highs = np.full(span, np.nan)
    lows = np.full(span, np.nan)
    position = (days["idx"] - first_idx).to_numpy()
    highs[position] = days["high"].to_numpy()
    lows[position] = days["low"].to_numpy()

    keep = position >= WEEK_52_DAYS - 1  # the window starts on or after the first day
    if not keep.any():
        return _empty()
    ends = position[keep]
    window_high = np.array([np.nanmax(highs[e - WEEK_52_DAYS + 1 : e + 1]) for e in ends])
    window_low = np.array([np.nanmin(lows[e - WEEK_52_DAYS + 1 : e + 1]) for e in ends])
    kept = days.filter(pl.Series(keep))
    return _rows(
        symbol,
        LevelType.WEEK_52,
        pl.Series(window_high),
        pl.Series(window_low),
        kept["confirmed_ms"],
        kept["end_ms"] + DAY_MS,
    )


def build_swing_levels(klines: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Swing high/low on 4h bars.

    A 4h bar whose high (low) is strictly higher (lower) than that of each of the 5
    bars on either side; ``available_from`` is when the 5th bar after it closes
    (20 hours after the bar itself closes). All 11 bars must be present. A swing
    level has no fixed expiry (``valid_until`` is null).
    """
    bars = _closed_periods(klines, BAR_4H_MS)
    n = SWING_BARS_EACH_SIDE
    if bars.height < 2 * n + 1:
        return _empty()
    idx = bars["idx"].to_numpy()
    high = bars["high"].to_numpy()
    low = bars["low"].to_numpy()
    confirmed = bars["confirmed_ms"].to_numpy()

    swing_high: list[tuple[float, int]] = []
    swing_low: list[tuple[float, int]] = []
    for i in range(n, bars.height - n):
        if idx[i + n] - idx[i - n] != 2 * n:
            continue  # a bar is missing from the 11-bar window
        others_high = np.concatenate((high[i - n : i], high[i + 1 : i + n + 1]))
        others_low = np.concatenate((low[i - n : i], low[i + 1 : i + n + 1]))
        if high[i] > others_high.max():
            swing_high.append((float(high[i]), int(confirmed[i + n])))
        if low[i] < others_low.min():
            swing_low.append((float(low[i]), int(confirmed[i + n])))

    frames = []
    for side, found in ((Side.HIGH, swing_high), (Side.LOW, swing_low)):
        if found:
            prices = pl.Series([price for price, _ in found], dtype=pl.Float64)
            available = pl.Series([when for _, when in found], dtype=pl.Int64)
            pair = (prices, None) if side is Side.HIGH else (None, prices)
            frames.append(_rows(symbol, LevelType.SWING_4H, *pair, available, None))
    return pl.concat(frames) if frames else _empty()


def build_round_number_levels(
    symbol: str, step: float | None = None, max_multiple: int = ROUND_NUMBER_MAX_MULTIPLE
) -> pl.DataFrame:
    """Round-number levels.

    Multiples 1..``max_multiple`` of the per-symbol step: 1,000 (BTC), 100 (ETH),
    10 (SOL) and 1 (AVAX). The set does not depend on any price data, so it is always
    available (``available_from`` 0) and cannot leak the future price range. Each
    price is listed as both a high and a low, since it can be broken in either
    direction.
    """
    if step is None:
        step = ROUND_NUMBER_STEP[symbol]
    prices = pl.Series([step * k for k in range(1, max_multiple + 1)], dtype=pl.Float64)
    available = pl.Series([0] * len(prices), dtype=pl.Int64)
    return _rows(symbol, LevelType.ROUND_NUMBER, prices, prices, available, None)


def build_level_table(
    klines: pl.DataFrame,
    symbol: str,
    *,
    round_number_step: float | None = None,
    round_number_max_multiple: int = ROUND_NUMBER_MAX_MULTIPLE,
) -> pl.DataFrame:
    """Build the full level table for one symbol: every type, each with ``available_from``.

    Args:
        klines: 1m klines with ``open_time_ms``, ``open``, ``high``, ``low``,
            ``close``, ``close_time_ms`` (UTC ms).
        symbol: Perpetual symbol.
        round_number_step: Round-number spacing; defaults to the symbol's step.
        round_number_max_multiple: Highest multiple of the step to list.

    Returns:
        Concatenation of the five builders. Must satisfy the lookahead rule: rows
        available at t are identical when klines are truncated at t.
    """
    table = pl.concat(
        [
            build_prev_day_levels(klines, symbol),
            build_prev_week_levels(klines, symbol),
            build_week_52_levels(klines, symbol),
            build_swing_levels(klines, symbol),
            build_round_number_levels(symbol, round_number_step, round_number_max_multiple),
        ]
    )
    return table.select(LEVEL_TABLE_COLUMNS).sort(
        COL_AVAILABLE_FROM, COL_LEVEL_TYPE, COL_SIDE, COL_PRICE
    )


def levels_as_of(levels: pl.DataFrame, ts: int) -> pl.DataFrame:
    """Return only the levels usable at ``ts``.

    Args:
        levels: A level table.
        ts: UTC epoch milliseconds.

    Returns:
        Rows with ``available_from <= ts``.
    """
    return levels.filter(pl.col(COL_AVAILABLE_FROM) <= ts)


def active_levels(levels: pl.DataFrame, ts: int) -> pl.DataFrame:
    """Return the levels being watched at ``ts``: available and not yet expired."""
    return levels.filter(
        (pl.col(COL_AVAILABLE_FROM) <= ts)
        & (pl.col(COL_VALID_UNTIL).is_null() | (pl.col(COL_VALID_UNTIL) > ts))
    )
