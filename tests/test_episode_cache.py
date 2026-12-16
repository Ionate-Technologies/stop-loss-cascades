"""Episode building and the memory-mapped cache (PRD Stage 4)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from stop_loss_cascades.backtest.costs import CostParams
from stop_loss_cascades.data import parquet, pipeline
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.features.build import MARKET_FIELDS
from stop_loss_cascades.rl import episode_build
from stop_loss_cascades.rl.episode_cache import EpisodeCache

SYMBOL = "TESTUSDT"
DAYS = [date(2022, 1, 9), date(2022, 1, 10), date(2022, 1, 11)]
COSTS = CostParams(taker_fee_bps=5.0)


def write_market(store: pipeline.Store) -> None:
    """Three days with a trade every 2 seconds, drifting down, and their 1-second tables."""
    rng = np.random.default_rng(3)
    for number, day in enumerate(DAYS):
        start, n = parquet.day_start_ms(day), 43_200
        ts = start + np.arange(n) * 2_000 + 500
        price = 100 - number - np.arange(n) / n + rng.normal(0, 0.01, n)
        trades = pl.DataFrame(
            {
                "agg_trade_id": np.arange(n) + number * n,
                "price": price,
                "qty": rng.exponential(100.0, n),
                "first_trade_id": np.arange(n),
                "last_trade_id": np.arange(n),
                "ts_ms": ts,
                "is_buyer_maker": rng.random(n) < 0.5,
            }
        )
        folder = pipeline.processed_dir(store, Market.USD_M, "trades", SYMBOL)
        parquet.write_parquet(trades, folder / f"date={day}" / "part.parquet")
        seconds = parquet.build_one_second_table(trades, None, None, day=day)
        folder = pipeline.processed_dir(store, Market.USD_M, "one_second", SYMBOL)
        parquet.write_parquet(seconds, folder / f"date={day}" / "part.parquet")


def write_events(store: pipeline.Store, moments: list[tuple[int, float, list[str]]]) -> None:
    events = pl.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(len(moments))],
            "symbol": SYMBOL,
            "ts_ms": [m[0] for m in moments],
            "direction": "down",
            "level_price": [m[1] for m in moments],
            "level_types": [m[2] for m in moments],
            "n_levels_merged": [len(m[2]) for m in moments],
            "sigma_bps": 20.0,
            "label": "cascade",
        }
    )
    folder = pipeline.processed_dir(store, Market.USD_M, "events", SYMBOL)
    parquet.write_parquet(events, folder / "month=2022-01" / "part.parquet")


@pytest.fixture
def built(tmp_path):
    store = pipeline.Store(tmp_path)
    write_market(store)
    day = parquet.day_start_ms(DAYS[1])
    # the first two overlap; the last one runs past midnight
    moments = [
        (day + 36_000_000, 99.5, ["prev_day"]),
        (day + 37_200_000, 99.5, ["round_number", "swing_4h"]),
        (day + 84_600_000, 99.5, ["round_number"]),
    ]
    write_events(store, moments)
    klines = pl.DataFrame(
        {"open_time_ms": [day, day + 60_000], "high": [99.2, 99.9], "low": [97.0, 98.0]}
    )
    status = episode_build.build_episodes_month(
        store, SYMBOL, date(2022, 1, 1), buffer=0.0005, costs=COSTS, klines=klines,
        unusable=set(), last_allowed=date(2022, 5, 31), commit="test",
    )  # fmt: skip
    assert status == "built"
    return store, moments


def test_cache_returns_the_exact_tape_of_each_episode(built, tmp_path) -> None:
    store, moments = built
    folder = episode_build.write_cache(store, [SYMBOL], tmp_path / "cache")
    cache = EpisodeCache.open(folder)
    assert len(cache) == 3
    trades = pipeline.processed_dir(store, Market.USD_M, "trades", SYMBOL)
    everything = pl.concat(
        pl.read_parquet(trades / f"date={d}" / "part.parquet") for d in DAYS
    )  # fmt: skip
    for i, (second, _, _) in enumerate(moments):
        episode = cache.episode(i)
        begin = episode.break_ms
        assert second <= begin < second + 1_000
        end = begin + 3_600_000 + COSTS.latency_ms + COSTS.fill_window_ms + 60_000
        want = everything.filter(pl.col("ts_ms").is_between(begin, end, closed="left"))
        np.testing.assert_array_equal(episode.tape.ts_ms, want["ts_ms"])
        np.testing.assert_array_equal(episode.tape.price, want["price"])
        np.testing.assert_allclose(episode.tape.quantity, want["qty"], rtol=1e-6)
        np.testing.assert_array_equal(episode.tape.is_sell, want["is_buyer_maker"])


def test_overlapping_episodes_share_their_trades(built) -> None:
    store, _ = built
    tape = pipeline.load_month_parts(store, Market.USD_M, "episode_tape", SYMBOL)
    assert tape["ts_ms"].is_sorted()
    assert tape["ts_ms"].n_unique() == tape.height  # one trade per time in this market


def test_lookahead_level_is_the_days_final_low_for_previous_day_levels_only(
    built, tmp_path
) -> None:
    store, _ = built
    cache = EpisodeCache.open(episode_build.write_cache(store, [SYMBOL], tmp_path / "cache"))
    column = MARKET_FIELDS.index("distance_from_level")
    first, second = cache.episode(0), cache.episode(1)
    assert first.market.shape == (241, 21)
    price = first.tape.price[0]
    assert first.market[0, column] == pytest.approx((price / 99.5 - 1) * 1e4 / 20, abs=1e-5)
    want = np.clip((price / 97.0 - 1) * 1e4 / 20, -10, 10)
    assert first.lookahead_distance[0] == pytest.approx(want, abs=1e-5)
    np.testing.assert_array_equal(second.lookahead_distance, second.market[:, column])


def test_sampling_is_uniform_over_asset_and_level_type(built, tmp_path) -> None:
    """prev_day holds 1 event, round_number 2, swing_4h 1; each type is drawn a third."""
    store, _ = built
    cache = EpisodeCache.open(episode_build.write_cache(store, [SYMBOL], tmp_path / "cache"))
    rng = np.random.default_rng(0)
    draws = np.bincount([cache.sample(rng) for _ in range(6_000)], minlength=3) / 6_000
    assert draws == pytest.approx([1 / 3, 1 / 6 + 1 / 3, 1 / 6], abs=0.03)


def test_a_subset_keeps_only_the_chosen_events(built, tmp_path) -> None:
    store, moments = built
    cache = EpisodeCache.open(episode_build.write_cache(store, [SYMBOL], tmp_path / "cache"))
    part = cache.subset(cache.events["ts_ms"].to_numpy() > moments[1][0])
    assert len(part) == 1
    assert part.sample(np.random.default_rng(0)) == 0
    assert part.episode(0).break_ms == cache.episode(2).break_ms
    with pytest.raises(ValueError, match="no events"):
        cache.subset(np.zeros(3, dtype=bool)).sample(np.random.default_rng(0))
