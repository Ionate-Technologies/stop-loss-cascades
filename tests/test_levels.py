"""Exact-value tests for the five level builders."""

from __future__ import annotations

import polars as pl

from stop_loss_cascades.levels import build
from stop_loss_cascades.levels.types import LEVEL_TABLE_COLUMNS, LevelType, Side

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
WEEK_MS = 7 * DAY_MS
BAR_MS = 4 * HOUR_MS
MONDAY = 4 * DAY_MS  # 1970-01-05


def bars(start_ms: int, bar_ms: int, highs: list[float], lows: list[float] | None = None):
    """One kline per bar, back to back from ``start_ms``."""
    lows = lows or [h - 10.0 for h in highs]
    opens = [start_ms + i * bar_ms for i in range(len(highs))]
    return pl.DataFrame(
        {
            "open_time_ms": opens,
            "open": highs,
            "high": highs,
            "low": lows,
            "close": highs,
            "close_time_ms": [t + bar_ms - 1 for t in opens],
        }
    )


def side(table: pl.DataFrame, which: Side) -> pl.DataFrame:
    return table.filter(pl.col("side") == which.value).sort("available_from")


def test_prev_day_levels():
    # day 0: hourly highs 100..123, lows 90..113; day 1: flat 200/190; day 2: half a day
    klines = pl.concat(
        [
            bars(0, HOUR_MS, [100.0 + h for h in range(24)]),
            bars(DAY_MS, HOUR_MS, [200.0] * 24),
            bars(2 * DAY_MS, HOUR_MS, [300.0] * 12),
        ]
    )
    table = build.build_prev_day_levels(klines, "BTCUSDT")
    assert table.columns == list(LEVEL_TABLE_COLUMNS)
    highs, lows = side(table, Side.HIGH), side(table, Side.LOW)
    assert highs["price"].to_list() == [123.0, 200.0]  # the unfinished day 2 gives no level
    assert lows["price"].to_list() == [90.0, 190.0]
    assert highs["available_from"].to_list() == [DAY_MS, 2 * DAY_MS]
    assert highs["valid_until"].to_list() == [2 * DAY_MS, 3 * DAY_MS]
    assert set(table["level_type"]) == {LevelType.PREV_DAY}


def test_first_day_needs_klines_from_its_start():
    klines = bars(6 * HOUR_MS, HOUR_MS, [100.0] * (18 + 24))  # starts at 06:00 on day 0
    table = build.build_prev_day_levels(klines, "BTCUSDT")
    assert side(table, Side.HIGH)["available_from"].to_list() == [2 * DAY_MS]  # day 1 only


def test_prev_week_levels_follow_iso_weeks():
    # starts on Thursday 1970-01-01: the first, partial week gives no level
    daily_highs = [float(100 + d) for d in range(4 + 14 + 3)]
    klines = bars(0, DAY_MS, daily_highs)
    table = build.build_prev_week_levels(klines, "BTCUSDT")
    highs, lows = side(table, Side.HIGH), side(table, Side.LOW)
    assert highs["price"].to_list() == [110.0, 117.0]  # Sunday of each full week
    assert lows["price"].to_list() == [94.0, 101.0]  # Monday of each full week, minus 10
    assert highs["available_from"].to_list() == [MONDAY + WEEK_MS, MONDAY + 2 * WEEK_MS]
    assert highs["valid_until"].to_list() == [MONDAY + 2 * WEEK_MS, MONDAY + 3 * WEEK_MS]


def test_week_52_levels_use_exactly_365_days():
    highs = [100.0] * 370
    highs[0] = 500.0  # day 0: inside the first window, outside the second
    highs[200] = 300.0
    lows = [50.0] * 370
    lows[1] = 10.0  # day 1: inside the first two windows, outside the third
    table = build.build_week_52_levels(bars(0, DAY_MS, highs, lows), "BTCUSDT")
    high, low = side(table, Side.HIGH), side(table, Side.LOW)
    # first level: days 0..364, available at the start of day 365
    assert high["available_from"][0] == 365 * DAY_MS
    assert high["valid_until"][0] == 366 * DAY_MS
    assert high["price"].to_list()[:3] == [500.0, 300.0, 300.0]
    assert low["price"].to_list()[:3] == [10.0, 10.0, 50.0]
    assert high.height == 370 - 364


def test_week_52_needs_a_full_year_of_klines():
    assert build.build_week_52_levels(bars(0, DAY_MS, [100.0] * 364), "BTCUSDT").is_empty()


def test_swing_levels_wait_for_the_fifth_bar_after():
    highs = [100.0, 101, 102, 103, 104, 105, 120, 105, 104, 103, 102, 101, 100, 99]
    lows = [h - 10.0 for h in highs]
    lows[7] = 50.0  # a swing low at bar 7
    table = build.build_swing_levels(bars(0, BAR_MS, highs, lows), "BTCUSDT")
    high, low = side(table, Side.HIGH), side(table, Side.LOW)
    assert high["price"].to_list() == [120.0]
    # bar 6 closes at 28 h; the 5th bar after it (bar 11) closes 20 hours later
    assert high["available_from"].to_list() == [7 * BAR_MS + 20 * HOUR_MS]
    assert low["price"].to_list() == [50.0]
    assert low["available_from"].to_list() == [8 * BAR_MS + 20 * HOUR_MS]
    assert table["valid_until"].null_count() == table.height


def test_swing_needs_a_strict_extreme_and_all_eleven_bars():
    tie = [100.0, 101, 102, 103, 104, 120, 120, 104, 103, 102, 101, 100, 99]
    assert build.build_swing_levels(bars(0, BAR_MS, tie), "BTCUSDT").is_empty()

    peak = [100.0, 101, 102, 103, 104, 105, 120, 105, 104, 103, 102, 101, 100]
    klines = bars(0, BAR_MS, peak)
    assert side(build.build_swing_levels(klines, "BTCUSDT"), Side.HIGH).height == 1
    missing_bar = klines.filter(pl.col("open_time_ms") != 9 * BAR_MS)
    assert build.build_swing_levels(missing_bar, "BTCUSDT").is_empty()
    too_short = klines.head(11)  # bar 6 has only four bars after it
    assert build.build_swing_levels(too_short, "BTCUSDT").is_empty()


def test_round_number_levels_do_not_depend_on_prices():
    table = build.build_round_number_levels("BTCUSDT")
    assert table.height == 2000
    high = side(table, Side.HIGH)
    assert (high["price"].min(), high["price"].max()) == (1_000.0, 1_000_000.0)
    assert table["available_from"].unique().to_list() == [0]
    assert table["valid_until"].null_count() == 2000
    avax = build.build_round_number_levels("AVAXUSDT", max_multiple=3)
    assert sorted(side(avax, Side.LOW)["price"].to_list()) == [1.0, 2.0, 3.0]
    custom = build.build_round_number_levels("TESTUSDT", step=0.5, max_multiple=2)
    assert sorted(custom["price"].unique().to_list()) == [0.5, 1.0]


def test_level_table_and_time_filters():
    klines = bars(0, HOUR_MS, [100.0 + (h % 24) for h in range(72)])
    table = build.build_level_table(klines, "BTCUSDT", round_number_max_multiple=2)
    assert table.columns == list(LEVEL_TABLE_COLUMNS)
    assert set(table["symbol"]) == {"BTCUSDT"}

    at = DAY_MS + HOUR_MS
    usable = build.levels_as_of(table, at)
    assert set(usable["level_type"]) == {LevelType.PREV_DAY, LevelType.ROUND_NUMBER}
    assert usable.filter(pl.col("level_type") == LevelType.PREV_DAY).height == 2

    late = 2 * DAY_MS + HOUR_MS  # day 0's level has expired, day 1's is watched
    watched = build.active_levels(table, late).filter(pl.col("level_type") == LevelType.PREV_DAY)
    assert watched["available_from"].unique().to_list() == [2 * DAY_MS]
    assert (
        build.levels_as_of(table, late).filter(pl.col("level_type") == LevelType.PREV_DAY).height
        == 4
    )


def test_empty_klines_give_only_round_numbers():
    empty = bars(0, HOUR_MS, [])
    table = build.build_level_table(empty, "ETHUSDT", round_number_max_multiple=1)
    assert table["level_type"].unique().to_list() == [LevelType.ROUND_NUMBER]
