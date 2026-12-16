"""Market regimes for the robustness splits (PRD Stage 6).

Every asset-day is labelled trend, range or crash from the 30 days before it. The rule
was fixed in docs/decisions.md on 16 Dec 2026.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms

WINDOW_DAYS = 30
TREND, RANGE, CRASH = "trend", "range", "crash"


def daily_measures(klines: pl.DataFrame) -> pl.DataFrame:
    """Return and volatility of the 30 days that ended at each day's opening midnight.

    Args:
        klines: 1-minute klines of one asset, any order.

    Returns:
        ``day`` (days since the epoch), ``return_30d`` (log) and ``volatility_30d`` (standard
        deviation of daily log returns); null where one of the closes needed is missing.
    """
    closes = (
        klines.sort("open_time_ms")
        .group_by((pl.col("open_time_ms") // DAY_MS).alias("day"), maintain_order=True)
        .agg(pl.col("close").last())
    )
    first, last = int(closes["day"].min()), int(closes["day"].max())
    every = pl.DataFrame({"day": pl.int_range(first, last + 2, eager=True)})
    log = every.join(closes, on="day", how="left").with_columns(pl.col("close").log().shift(1))
    return log.select(
        "day",
        (pl.col("close") - pl.col("close").shift(WINDOW_DAYS)).alias("return_30d"),
        pl.col("close").diff().rolling_std(WINDOW_DAYS).alias("volatility_30d"),
    )


def label_days(klines: pl.DataFrame, symbol: str, first: date, last: date) -> pl.DataFrame:
    """Regime of every day of one asset, with cut points from the days ``first`` to ``last``."""
    table = daily_measures(klines)
    inside = pl.col("day").is_between(day_start_ms(first) // DAY_MS, day_start_ms(last) // DAY_MS)
    used = table.filter(inside).drop_nulls()
    low, high = (used["return_30d"].quantile(q, "linear") for q in (1 / 3, 2 / 3))
    volatile = used["volatility_30d"].quantile(2 / 3, "linear")
    change = pl.col("return_30d")
    regime = (
        pl.when(change.is_null() | pl.col("volatility_30d").is_null())
        .then(None)
        .when((change <= low) & (pl.col("volatility_30d") > volatile))
        .then(pl.lit(CRASH))
        .when((change > low) & (change <= high))
        .then(pl.lit(RANGE))
        .otherwise(pl.lit(TREND))
    )
    return table.with_columns(pl.lit(symbol).alias("symbol"), regime.alias("regime"))


def add_regime(table: pl.DataFrame, days: pl.DataFrame) -> pl.DataFrame:
    """``table`` (with ``symbol`` and ``ts_ms``) with the regime of each row's day."""
    return (
        table.with_columns((pl.col("ts_ms") // DAY_MS).alias("day"))
        .join(days.select("symbol", "day", "regime"), on=["symbol", "day"], how="left")
        .drop("day")
    )
