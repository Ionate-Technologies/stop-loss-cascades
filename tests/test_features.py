"""Market features at the break and at every later step (PRD Stage 4)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from stop_loss_cascades.backtest.tape import Tape
from stop_loss_cascades.features import build
from stop_loss_cascades.features.build import BreakContext, SecondsTable, market_features
from stop_loss_cascades.rl.env import OBS_FIELDS

BREAK = 90_000_500
"""01:00:00.5 on the second day, so a full day of seconds comes before it."""


def random_market(seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Trades and a 1-second table over 28 hours, with a 5-minute open-interest stamp."""
    rng = np.random.default_rng(seed)
    n = 60_000
    ts = np.sort(rng.integers(0, 100_800_000, n))
    trades = pl.DataFrame(
        {
            "agg_trade_id": np.arange(n),
            "ts_ms": ts,
            "price": 100 * np.exp(np.cumsum(rng.normal(0, 2e-4, n))),
            "qty": rng.exponential(1.0, n),
            "is_buyer_maker": rng.random(n) < 0.5,
        }
    )
    seconds = (
        trades.group_by((pl.col("ts_ms") // 1000 * 1000).alias("ts_ms"))
        .agg(
            pl.col("qty").filter(~pl.col("is_buyer_maker")).sum().alias("buy_volume"),
            pl.col("qty").filter(pl.col("is_buyer_maker")).sum().alias("sell_volume"),
            pl.col("price").last().alias("last_price"),
        )
        .sort("ts_ms")
    )
    grid = pl.DataFrame({"ts_ms": np.arange(0, 100_800_000, 1000)})
    stamp = rng.normal(1e6, 1e4, 100_800 // 300)
    table = grid.join(seconds, on="ts_ms", how="left").with_columns(
        pl.col("buy_volume", "sell_volume").fill_null(0.0),
        pl.col("last_price").forward_fill(),
        pl.Series("open_interest", np.repeat(stamp, 300)),
        pl.Series("funding_rate", np.repeat([1e-4, -2e-4, 3e-4, 1e-4], 25_200)),
    )
    return trades, table


def context(**changes: object) -> BreakContext:
    values = {
        "break_ms": BREAK,
        "down": True,
        "level_price": 100.0,
        "level_types": ("prev_day", "round_number"),
        "n_levels_merged": 3,
        "sigma_bps": 50.0,
    }
    return BreakContext(**{**values, **changes})


def named(row: np.ndarray) -> dict[str, float]:
    return dict(zip(build.MARKET_FIELDS, row.tolist(), strict=True))


def test_market_fields_are_the_first_part_of_the_observation() -> None:
    assert OBS_FIELDS[: len(build.MARKET_FIELDS)] == build.MARKET_FIELDS
    assert len(build.MARKET_FIELDS) == 21


def test_episode_features_never_use_anything_printed_after_the_step() -> None:
    trades, table = random_market()
    times = BREAK + np.arange(241) * 15_000
    full = market_features(
        context(), Tape.from_frame(trades), SecondsTable.from_frame(table), times
    )
    assert np.isfinite(full).all()
    for step in (0, 1, 17, 120, 240):
        at = int(times[step])
        cut_table = table.filter(pl.col("ts_ms") <= at).with_columns(
            # the second that contains the step is still running: its totals are not known yet
            pl.when(pl.col("ts_ms") + 1000 > at).then(1e9).otherwise(pl.col(name)).alias(name)
            for name in ("buy_volume", "sell_volume", "last_price")
        )
        cut = market_features(
            context(),
            Tape.from_frame(trades.filter(pl.col("ts_ms") <= at)),
            SecondsTable.from_frame(cut_table),
            times[: step + 1],
        )
        np.testing.assert_array_equal(cut, full[: step + 1])


def test_values_on_a_simple_tape() -> None:
    """Price 101 for an hour, then 99.5 at the break with 8 sold in its second."""
    trades = pl.DataFrame(
        {
            "ts_ms": [BREAK - 3_600_000, BREAK - 59_000, BREAK - 14_000, BREAK - 400, BREAK],
            "price": [101.0, 100.6, 100.5, 100.1, 99.5],
            "qty": [1.0, 1.0, 1.0, 3.0, 5.0],
            "is_buyer_maker": [False, False, False, True, True],
        }
    )
    n = 90_001
    sells = np.where(np.arange(n) % 2 == 0, 1.0, 3.0)  # mean 2, standard deviation 1
    table = pl.DataFrame(
        {
            "ts_ms": np.arange(n) * 1000,
            "buy_volume": np.zeros(n),
            "sell_volume": sells,
            "last_price": np.full(n, 101.0),
            "open_interest": np.where(np.arange(n) < 90_000, 1000.0, 990.0),
            "funding_rate": np.full(n, 1e-4),
        }
    )
    row = market_features(
        context(), Tape.from_frame(trades), SecondsTable.from_frame(table), np.array([BREAK])
    )[0]
    got = named(row)
    assert got["level_prev_day"] == got["level_round_number"] == 1
    assert got["level_prev_week"] == got["level_week_52"] == got["level_swing_4h"] == 0
    assert got["break_direction"] == -1
    assert got["merged_level_count"] == 3
    assert got["distance_from_level"] == pytest.approx(-50 / 50)
    assert got["ret_60m"] == pytest.approx(math.log(99.5 / 101) * 1e4 / 50)
    assert got["ret_15m"] == pytest.approx(math.log(99.5 / 101) * 1e4 / (50 * 0.5))
    assert got["ret_1m"] == got["ret_15s"] == -10  # clipped
    assert got["flow_z_peak_10s"] == pytest.approx(math.log1p(6))  # (8 - 2) / 1
    assert got["flow_z_peak_60s"] == pytest.approx(math.log1p(6))
    assert got["oi_change"] == pytest.approx(-1.0)  # percent
    assert got["liquidation_proxy"] == pytest.approx(math.log1p(6))
    assert got["funding_rate"] == pytest.approx(1.0)  # bps
    assert got["sigma"] == pytest.approx(0.0)
    assert got["tod_sin"] == pytest.approx(math.sin(2 * math.pi * 3_600_500 / 86_400_000))


def test_flow_follows_the_break_direction_and_proxy_needs_a_falling_open_interest() -> None:
    trades, table = random_market()
    tape, seconds = Tape.from_frame(trades), SecondsTable.from_frame(table)
    times = BREAK + np.arange(241) * 15_000
    down = market_features(context(), tape, seconds, times)
    up = market_features(context(down=False), tape, seconds, times)
    flow, oi, proxy = (
        build.MARKET_FIELDS.index(f) for f in ("flow_z_peak_60s", "oi_change", "liquidation_proxy")
    )
    assert not np.allclose(down[:, flow], up[:, flow])
    falling = down[:, oi] < 0
    assert falling.any() and (~falling).any()
    np.testing.assert_array_equal(down[falling, proxy], down[falling, flow])
    assert (down[~falling, proxy] == 0).all()


def test_missing_open_interest_reads_as_no_change() -> None:
    trades, table = random_market()
    table = table.with_columns(pl.lit(None, pl.Float64).alias("open_interest"))
    got = market_features(
        context(), Tape.from_frame(trades), SecondsTable.from_frame(table), np.array([BREAK])
    )
    assert named(got[0])["oi_change"] == 0
