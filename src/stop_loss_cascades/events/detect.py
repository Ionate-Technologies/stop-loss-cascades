"""Break detection (PRD Stage 2).

A down-break happens when a trade prints at or below level x (1 - 0.05%), after price
traded above the level within the previous 60 minutes; up-breaks mirror this for
highs. De-duplication: one event per level per day, a 30-minute cooldown on that
level after an event, and levels within 0.1% of each other merge into one event
tagged with every level type involved.

Detection runs on the 1-second table, whose per-second high and low are the highest
and lowest trade prints, so a break is found at the second in which the breaking
trade printed. Lows are tested for down-breaks and highs for up-breaks. The look-back
counts only trades at or after the level became available.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.events.seconds import (
    SECOND_MS,
    SECONDS_PER_DAY,
    SecondsChunk,
    trailing_max,
    trailing_min,
)
from stop_loss_cascades.levels.types import BreakDirection, LevelType, Side

DAY_MS = SECONDS_PER_DAY * SECOND_MS

EVENT_SCHEMA: dict[str, pl.DataType] = {
    "event_id": pl.String(),
    "symbol": pl.String(),
    "ts_ms": pl.Int64(),
    "direction": pl.String(),
    "level_price": pl.Float64(),
    "level_types": pl.List(pl.String()),
    "n_levels_merged": pl.Int64(),
}
"""Columns written by :func:`detect_events`; ``ts_ms`` is the start of the break second."""


@dataclass(frozen=True, slots=True)
class BreakEvent:
    """One detected break, possibly merging several levels."""

    symbol: str
    break_ts_ms: int
    """UTC epoch milliseconds of the second in which the breaking trade printed."""
    direction: BreakDirection
    level_price: float
    level_types: tuple[LevelType, ...]
    """Every level type involved after merging."""
    n_levels_merged: int


def watched_levels(levels: pl.DataFrame, params: EventParams) -> pl.DataFrame:
    """The level table with an expiry for every level.

    Swing levels, which have no calendar expiry, are watched for
    ``params.swing_watch_days`` after they become available. Round numbers never expire.
    """
    watch_ms = params.swing_watch_days * DAY_MS
    return levels.with_columns(
        pl.when(pl.col("level_type") == LevelType.SWING_4H.value)
        .then(pl.col("available_from") + watch_ms)
        .otherwise(pl.col("valid_until"))
        .fill_null(np.iinfo(np.int64).max)
        .alias("valid_until")
    )


def levels_for_day(watched: pl.DataFrame, day_start: int) -> pl.DataFrame:
    """Levels that are watched at some point during the UTC day starting at ``day_start``."""
    return watched.filter(
        (pl.col("available_from") < day_start + DAY_MS) & (pl.col("valid_until") > day_start)
    )


def detect_raw_breaks(
    chunk: SecondsChunk,
    watched: pl.DataFrame,
    day: date,
    params: EventParams,
    prior_high: np.ndarray,
    prior_low: np.ndarray,
    last_break: dict[tuple[str, str, float], int],
) -> list[dict[str, object]]:
    """Find the first break of each watched level on one day, before merging.

    Args:
        chunk: 1-second arrays covering the day and the hour before it.
        watched: Output of :func:`watched_levels`.
        day: The UTC day to scan.
        params: Break buffer, look-back and cooldown.
        prior_high: Highest print in the ``lookback_s`` seconds before each second.
        prior_low: Lowest print in the ``lookback_s`` seconds before each second.
        last_break: Index of each level's most recent break, updated in place; it
            carries the cooldown across midnight.

    Returns:
        One row per broken level: ``index``, ``direction``, ``level_type``, ``price``.
    """
    where = chunk.day_slice(day)
    if where.start < 0 or where.stop > chunk.size or not chunk.valid[where.start]:
        return []
    day_start = chunk.ts_of(where.start)
    high = np.where(np.isnan(chunk.high_price), -np.inf, chunk.high_price)
    low = np.where(np.isnan(chunk.low_price), np.inf, chunk.low_price)

    reach_from = max(where.start - params.lookback_s, 0)
    seen_low = low[reach_from : where.stop].min()
    seen_high = high[reach_from : where.stop].max()
    todays = levels_for_day(watched, day_start).filter(
        pl.col("price").is_between(seen_low, seen_high, closed="both")
    )

    found: list[dict[str, object]] = []
    for level_type, side, price, available_from, valid_until in todays.select(
        "level_type", "side", "price", "available_from", "valid_until"
    ).iter_rows():
        key = (level_type, side, price)
        available_idx = chunk.index_of(available_from)
        start = max(where.start, available_idx, last_break.get(key, -(10**12)) + params.cooldown_s)
        stop = min(where.stop, chunk.index_of(min(valid_until, chunk.ts_of(chunk.size))))
        if start >= stop:
            continue

        down = side == Side.LOW.value
        if down:
            hit = low[start:stop] <= price * (1 - params.break_buffer)
            other_side = prior_high[start:stop].copy()
        else:
            hit = high[start:stop] >= price * (1 + params.break_buffer)
            other_side = prior_low[start:stop].copy()
        if not hit.any():
            continue

        # Inside the first hour of a level's life, only prints since it became
        # available count as "traded on the other side".
        limited_until = min(available_idx + params.lookback_s, stop)
        if available_idx >= 0 and limited_until > start:
            since = (high if down else low)[available_idx:limited_until]
            running = np.maximum.accumulate(since) if down else np.minimum.accumulate(since)
            before = np.concatenate(([-np.inf if down else np.inf], running[:-1]))
            other_side[: limited_until - start] = before[start - available_idx :]

        ok = hit & ((other_side > price) if down else (other_side < price))
        if not ok.any():
            continue
        index = start + int(np.argmax(ok))
        last_break[key] = index
        found.append(
            {
                "index": index,
                "direction": (BreakDirection.DOWN if down else BreakDirection.UP).value,
                "level_type": level_type,
                "price": price,
            }
        )
    return found


def merge_close_levels(
    breaks: list[dict[str, object]], tolerance: float
) -> list[dict[str, object]]:
    """Merge one day's breaks of levels within ``tolerance`` of each other.

    Breaks in the same direction are chained by price: neighbours closer than the
    tolerance join one event. The merged event happens at the earliest break, at the
    price of the level that broke first, and carries every level type involved.

    Returns:
        One row per event: ``index``, ``direction``, ``level_price``, ``level_types``,
        ``n_levels_merged``.
    """
    events: list[dict[str, object]] = []
    for direction in (BreakDirection.DOWN.value, BreakDirection.UP.value):
        same = sorted((b for b in breaks if b["direction"] == direction), key=lambda b: b["price"])
        cluster: list[dict[str, object]] = []
        for item in [*same, None]:
            if (
                item is not None
                and cluster
                and item["price"] - cluster[-1]["price"] <= tolerance * cluster[-1]["price"]
            ):
                cluster.append(item)
                continue
            if cluster:
                # earliest break; on a tie the level price reached first in that direction
                sign = -1 if direction == BreakDirection.DOWN.value else 1
                first = min(cluster, key=lambda b: (b["index"], sign * b["price"]))
                events.append(
                    {
                        "index": first["index"],
                        "direction": direction,
                        "level_price": first["price"],
                        "level_types": sorted({b["level_type"] for b in cluster}),
                        "n_levels_merged": len({(b["level_type"], b["price"]) for b in cluster}),
                    }
                )
            cluster = [item] if item is not None else []
    return sorted(events, key=lambda e: (e["index"], e["direction"]))


def detect_events(
    chunk: SecondsChunk,
    levels: pl.DataFrame,
    days: list[date],
    params: EventParams,
    warmup_days: list[date] | None = None,
) -> pl.DataFrame:
    """Detect, de-duplicate and merge the break events of ``days``.

    Args:
        chunk: 1-second arrays covering ``days``, the hour before the first of them and
            any ``warmup_days``.
        levels: The symbol's level table.
        days: UTC days to report events for, in order.
        warmup_days: Earlier days scanned only so that the 30-minute cooldown carries
            across midnight into the first reported day.

    Returns:
        The event table (:data:`EVENT_SCHEMA`) plus ``index``, the event's position in
        ``chunk``.
    """
    watched = watched_levels(levels, params)
    prior_high = np.concatenate(([-np.inf], trailing_max(chunk.high_price, params.lookback_s)[:-1]))
    prior_low = np.concatenate(([np.inf], trailing_min(chunk.low_price, params.lookback_s)[:-1]))

    last_break: dict[tuple[str, str, float], int] = {}
    for day in warmup_days or []:
        detect_raw_breaks(chunk, watched, day, params, prior_high, prior_low, last_break)

    rows: list[dict[str, object]] = []
    for day in days:
        raw = detect_raw_breaks(chunk, watched, day, params, prior_high, prior_low, last_break)
        for event in merge_close_levels(raw, params.merge_tolerance):
            ts_ms = chunk.ts_of(event["index"])
            rows.append(
                {
                    "event_id": (
                        f"{chunk.symbol}-{ts_ms}-{event['direction']}-{event['level_price']:g}"
                    ),
                    "symbol": chunk.symbol,
                    "ts_ms": ts_ms,
                    "direction": event["direction"],
                    "level_price": event["level_price"],
                    "level_types": event["level_types"],
                    "n_levels_merged": event["n_levels_merged"],
                    "index": event["index"],
                }
            )
    return pl.DataFrame(rows, schema={**EVENT_SCHEMA, "index": pl.Int64})
