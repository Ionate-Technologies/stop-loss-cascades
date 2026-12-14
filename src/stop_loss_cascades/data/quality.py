"""Data-quality checks (PRD Stage 1).

Runs the four checks from the plan on the trade tape: gaps over 60 seconds,
duplicate trade IDs, prices beyond 20% of the 1-minute median, and missing days.
Any day failing a check is listed in the committed quality report and excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

MAX_GAP_SECONDS = 60
"""A gap between consecutive trades longer than this is flagged."""

MAX_PRICE_DEVIATION = 0.20
"""A price further than 20% from the 1-minute median is flagged."""


@dataclass(frozen=True, slots=True)
class DayQuality:
    """Quality outcome for one symbol-day."""

    symbol: str
    day: date
    gaps_over_60s: int
    duplicate_trade_ids: int
    price_outliers: int
    missing: bool

    @property
    def excluded(self) -> bool:
        """A day failing any check is excluded from the study."""
        return (
            self.missing
            or self.gaps_over_60s > 0
            or self.duplicate_trade_ids > 0
            or self.price_outliers > 0
        )


def find_gaps(trades: pl.LazyFrame, max_gap_seconds: int = MAX_GAP_SECONDS) -> pl.DataFrame:
    """Find gaps between consecutive trades longer than ``max_gap_seconds``.

    Returns:
        Frame of ``symbol``, ``gap_start_ms``, ``gap_end_ms`` for each gap.
    """
    raise NotImplementedError("TODO(Stage 1): detect trade-tape gaps over 60 s")


def find_duplicate_trade_ids(trades: pl.LazyFrame) -> pl.DataFrame:
    """Find repeated ``agg_trade_id`` values within a symbol.

    Returns:
        Frame of ``symbol``, ``agg_trade_id``, ``count`` for ids appearing more than once.
    """
    raise NotImplementedError("TODO(Stage 1): detect duplicate trade IDs")


def find_price_outliers(
    trades: pl.LazyFrame, max_deviation: float = MAX_PRICE_DEVIATION
) -> pl.DataFrame:
    """Find trades priced beyond 20% of the 1-minute median price.

    Returns:
        Frame of the offending trades with their 1-minute median alongside.
    """
    raise NotImplementedError("TODO(Stage 1): flag prices beyond 20% of the 1-minute median")


def find_missing_days(present: list[date], symbol: str, start: date, end: date) -> list[date]:
    """List calendar days in ``[start, end]`` with no data for ``symbol``."""
    raise NotImplementedError("TODO(Stage 1): list missing days in the window")


def write_quality_report(results: list[DayQuality], out_path: Path) -> Path:
    """Write the quality report, listing every failing (excluded) symbol-day.

    Returns:
        Path of the written report, intended to be committed.
    """
    raise NotImplementedError("TODO(Stage 1): write the data-quality report")
