"""Level lookahead test (PRD Stage 1 acceptance criterion; Stage 3 flag lookahead_levels)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from stop_loss_cascades.levels.build import build_level_table, levels_as_of
from stop_loss_cascades.levels.types import LevelType

MINUTE_MS = 60_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
SYMBOL = "BTCUSDT"
KEY = ["level_type", "side", "price", "available_from"]


def _klines(n_bars: int, bar_ms: int, seed: int) -> pl.DataFrame:
    """Deterministic klines on a seeded random walk around 30,000."""
    rng = np.random.default_rng(seed)
    close = 30_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n_bars)))
    spread = np.abs(rng.normal(0.0, 0.001, n_bars)) * close
    open_time = np.arange(n_bars, dtype=np.int64) * bar_ms
    return pl.DataFrame(
        {
            "open_time_ms": open_time,
            "open": close,
            "high": close + spread,
            "low": close - spread,
            "close": close,
            "close_time_ms": open_time + bar_ms - 1,
        }
    )


def _assert_no_lookahead(klines: pl.DataFrame, timestamps: list[int]) -> pl.DataFrame:
    """For every t, the set of levels returned for t when the level table is built
    from klines truncated at t is identical (same type, side, price, available_from)
    to the set returned for t from the level table built on the full data.
    """
    full_table = build_level_table(klines, SYMBOL)
    for t in timestamps:
        truncated = klines.filter(pl.col("close_time_ms") <= t)
        from_truncated = levels_as_of(build_level_table(truncated, SYMBOL), t)
        from_full = levels_as_of(full_table, t)
        assert from_truncated.select(KEY).sort(KEY).equals(from_full.select(KEY).sort(KEY)), t
    return full_table


def test_levels_identical_when_built_on_truncated_klines() -> None:
    """Twelve days of 1m klines, checked every 97 minutes: daily, swing and round levels."""
    klines = _klines(12 * 1440, MINUTE_MS, seed=7)
    grid = list(range(DAY_MS, 12 * DAY_MS + 1, 97 * MINUTE_MS))
    boundaries = [day * DAY_MS + shift for day in range(1, 13) for shift in (-1, 0, 1)]
    table = _assert_no_lookahead(klines, grid + boundaries)
    types = set(levels_as_of(table, 12 * DAY_MS)["level_type"])
    assert {LevelType.PREV_DAY, LevelType.SWING_4H, LevelType.ROUND_NUMBER} <= types


def test_levels_identical_when_the_tape_has_holes_at_period_boundaries() -> None:
    """Minutes missing across midnight must not let a level appear early or late."""
    klines = _klines(8 * 1440, MINUTE_MS, seed=11)
    hole_start = 5 * DAY_MS - 10 * MINUTE_MS  # 23:50 on day 4 ...
    hole_end = 5 * DAY_MS + 7 * MINUTE_MS  # ... to 00:07 on day 5
    holed = klines.filter(
        (pl.col("open_time_ms") < hole_start) | (pl.col("open_time_ms") >= hole_end)
    )
    around = list(range(hole_start - 5 * MINUTE_MS, hole_end + 5 * MINUTE_MS, MINUTE_MS // 2))
    table = _assert_no_lookahead(holed, around + list(range(DAY_MS, 8 * DAY_MS, 53 * MINUTE_MS)))

    day_4 = table.filter(
        (pl.col("level_type") == LevelType.PREV_DAY)
        & pl.col("valid_until").eq(6 * DAY_MS)  # the level for the day after day 4
    )
    # Day 4 is only known to have closed when the first kline after the hole closes.
    assert day_4["available_from"].unique().to_list() == [hole_end + MINUTE_MS]


@pytest.mark.parametrize("seed", [1, 2])
def test_weekly_and_52_week_levels_identical_on_truncated_klines(seed: int) -> None:
    """400 days of hourly klines, so the weekly and 52-week levels are exercised too."""
    klines = _klines(400 * 24, HOUR_MS, seed=seed)
    grid = [day * DAY_MS + shift for day in range(360, 401, 3) for shift in (0, 5 * HOUR_MS)]
    table = _assert_no_lookahead(klines, grid)
    types = set(levels_as_of(table, 400 * DAY_MS)["level_type"])
    assert types == {level_type.value for level_type in LevelType}
