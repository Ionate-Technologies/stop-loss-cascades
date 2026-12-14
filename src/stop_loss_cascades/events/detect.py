"""Break detection (PRD Stage 2).

A down-break happens when a trade prints at or below level x (1 - 0.05%), after price
traded above the level within the previous 60 minutes; up-breaks mirror this for
highs. De-duplication: one event per level per day, a 30-minute cooldown on that
level after an event, and levels within 0.1% of each other merge into one event
tagged with every level type involved.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from stop_loss_cascades.levels.types import BreakDirection, LevelType

BREAK_BUFFER = 0.0005
"""Trade must print 0.05% beyond the level."""

LOOKBACK_MINUTES = 60
"""Price must have traded on the other side of the level within this window."""

COOLDOWN_MINUTES = 30
"""A level is ignored for this long after an event."""

MERGE_TOLERANCE = 0.001
"""Levels within 0.1% of each other merge into one event."""


@dataclass(frozen=True, slots=True)
class BreakEvent:
    """One detected break, possibly merging several levels."""

    symbol: str
    break_ts_ms: int
    """UTC epoch milliseconds of the breaking trade."""
    direction: BreakDirection
    level_price: float
    level_types: tuple[LevelType, ...]
    """Every level type involved after merging."""
    n_levels_merged: int


def detect_raw_breaks(trades: pl.LazyFrame, levels: pl.DataFrame) -> pl.DataFrame:
    """Find every trade that breaks an available level, before de-duplication.

    Down-break: trade price <= level x (1 - 0.05%) after price traded above the level
    in the previous 60 minutes. Up-breaks mirror. Only levels with
    ``available_from <= trade time`` are considered.

    Returns:
        One row per (level, first qualifying trade) with the break timestamp.
    """
    raise NotImplementedError("TODO(Stage 2): detect raw level breaks on the trade tape")


def deduplicate_breaks(raw_breaks: pl.DataFrame) -> pl.DataFrame:
    """Apply one event per level per day and the 30-minute per-level cooldown."""
    raise NotImplementedError("TODO(Stage 2): one event per level per day, 30-minute cooldown")


def merge_close_levels(breaks: pl.DataFrame, tolerance: float = MERGE_TOLERANCE) -> pl.DataFrame:
    """Merge levels within 0.1% of each other into one event tagged with all level types."""
    raise NotImplementedError("TODO(Stage 2): merge levels within 0.1% into single events")


def detect_events(trades: pl.LazyFrame, levels: pl.DataFrame) -> pl.DataFrame:
    """Full Stage 2 pipeline: raw breaks, de-duplication, merging; returns the event table."""
    raise NotImplementedError("TODO(Stage 2): compose detection, de-duplication and merging")
