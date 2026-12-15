"""Offline tests for Stage 2: detection, outcomes, controls, the trade, proxy and statistics."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from stop_loss_cascades.cli import app
from stop_loss_cascades.data import parquet, quality
from stop_loss_cascades.eval import bootstrap
from stop_loss_cascades.eval.multiple_testing import benjamini_hochberg
from stop_loss_cascades.events import controls, detect, fixed_rule, outcomes, study
from stop_loss_cascades.events import seconds as sec
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.levels.build import LEVEL_TABLE_SCHEMA, build_level_table
from stop_loss_cascades.proxy import liquidation

runner = CliRunner()
DAY = 86_400
FIRST = date(2022, 1, 1)
PARAMS = EventParams()


def flat_chunk(n_days: int = 2, price: float = 100.0) -> dict[str, np.ndarray]:
    """Arrays for ``n_days`` of a market that trades every second at one price."""
    n = n_days * DAY
    return {
        "buy_volume": np.full(n, 10.0),
        "sell_volume": np.full(n, 10.0),
        "last_price": np.full(n, price),
        "high_price": np.full(n, price),
        "low_price": np.full(n, price),
        "open_interest": np.full(n, 1000.0),
        "funding_rate": np.full(n, 0.0001),
    }


def make_chunk(arrays: dict[str, np.ndarray], symbol: str = "TESTUSDT") -> sec.SecondsChunk:
    n = len(arrays["last_price"])
    arrays = dict(arrays)
    arrays.setdefault("buy_notional", arrays["buy_volume"] * arrays["last_price"])
    arrays.setdefault("sell_notional", arrays["sell_volume"] * arrays["last_price"])
    return sec.SecondsChunk(
        symbol=symbol, first_day=FIRST, n_days=n // DAY, valid=np.ones(n, dtype=bool), **arrays
    )


def set_price(arrays: dict[str, np.ndarray], where: slice, price: float) -> None:
    for name in ("last_price", "high_price", "low_price"):
        arrays[name][where] = price


def level_rows(rows: list[tuple[str, str, float, int, int | None]]) -> pl.DataFrame:
    """Level table from (type, side, price, available_from index, valid_until index)."""
    t0 = parquet.day_start_ms(FIRST)
    return pl.DataFrame(
        [
            {
                "symbol": "TESTUSDT",
                "level_type": level_type,
                "side": side,
                "price": price,
                "available_from": t0 + available * 1000,
                "valid_until": None if until is None else t0 + until * 1000,
            }
            for level_type, side, price, available, until in rows
        ],
        schema=LEVEL_TABLE_SCHEMA,
    )


DAY2 = [FIRST + timedelta(days=1)]


# ------------------------------------------------------------------ detection


def test_down_break_needs_the_buffer_and_a_print_above_the_level():
    arrays = flat_chunk()
    t = DAY + 7_200  # 02:00 on day 2
    set_price(arrays, slice(t, t + 10), 99.96)  # 4 bps below the level: not a break
    set_price(arrays, slice(t + 10, t + 20), 99.95)  # 5 bps below: the break
    set_price(arrays, slice(t + 20, 2 * DAY), 99.0)
    chunk = make_chunk(arrays)
    levels = level_rows([("prev_day", "low", 100.0, DAY, 2 * DAY)])

    # price sat exactly at the level, never above it: no break
    assert detect.detect_events(chunk, levels, DAY2, PARAMS).is_empty()

    arrays["high_price"][t - 600] = 100.01  # a print above the level 10 minutes earlier
    events = detect.detect_events(make_chunk(arrays), levels, DAY2, PARAMS)
    assert events["index"].to_list() == [t + 10]
    row = events.row(0, named=True)
    assert (row["direction"], row["level_price"], row["level_types"]) == (
        "down",
        100.0,
        ["prev_day"],
    )
    assert row["ts_ms"] == parquet.day_start_ms(FIRST) + (t + 10) * 1000

    arrays["high_price"][t - 600] = 100.0
    arrays["high_price"][t - 3_700] = 100.01  # above, but more than 60 minutes before
    assert detect.detect_events(make_chunk(arrays), levels, DAY2, PARAMS).is_empty()


def test_up_break_mirrors_and_lows_are_not_broken_upward():
    arrays = flat_chunk(price=99.9)
    t = DAY + 5_000
    set_price(arrays, slice(t, 2 * DAY), 100.05)
    chunk = make_chunk(arrays)
    high = level_rows([("prev_day", "high", 100.0, DAY, 2 * DAY)])
    low = level_rows([("prev_day", "low", 100.0, DAY, 2 * DAY)])
    events = detect.detect_events(chunk, high, DAY2, PARAMS)
    assert events["index"].to_list() == [t] and events["direction"].to_list() == ["up"]
    assert detect.detect_events(chunk, low, DAY2, PARAMS).is_empty()


def test_lookback_only_counts_prints_since_the_level_became_available():
    arrays = flat_chunk(price=100.5)  # above the level all of day 1
    set_price(arrays, slice(DAY, 2 * DAY), 99.9)  # day 2 opens already below it
    chunk = make_chunk(arrays)
    levels = level_rows([("prev_day", "low", 100.0, DAY, 2 * DAY)])
    # yesterday's prints above the level do not count: the level did not exist yet
    assert detect.detect_events(chunk, levels, DAY2, PARAMS).is_empty()

    arrays["high_price"][DAY + 100] = 100.2  # trades above after becoming available
    events = detect.detect_events(make_chunk(arrays), levels, DAY2, PARAMS)
    assert events["index"].to_list() == [DAY + 101]


def test_one_event_per_level_per_day_and_expired_levels_are_ignored():
    arrays = flat_chunk()
    for start in (DAY + 4_000, DAY + 20_000):  # two separate dips below the level
        arrays["high_price"][start - 60] = 100.1
        set_price(arrays, slice(start, start + 600), 99.9)
    chunk = make_chunk(arrays)
    levels = level_rows([("prev_day", "low", 100.0, DAY, 2 * DAY)])
    assert detect.detect_events(chunk, levels, DAY2, PARAMS)["index"].to_list() == [DAY + 4_000]
    expired = level_rows([("prev_day", "low", 100.0, DAY, DAY + 3_000)])
    assert detect.detect_events(chunk, expired, DAY2, PARAMS).is_empty()


def test_cooldown_carries_across_midnight():
    arrays = flat_chunk(n_days=3)
    late = 2 * DAY - 600  # 23:50 on day 2
    arrays["high_price"][late - 60] = 100.1
    set_price(arrays, slice(late, late + 60), 99.9)
    early = 2 * DAY + 600  # 00:10 on day 3, 20 minutes later
    arrays["high_price"][early - 60] = 100.1
    set_price(arrays, slice(early, early + 60), 99.9)
    after = 2 * DAY + 3_000  # 00:50 on day 3, an hour after the first break
    arrays["high_price"][after - 60] = 100.1
    set_price(arrays, slice(after, after + 60), 99.9)
    chunk = make_chunk(arrays)
    levels = level_rows([("round_number", "low", 100.0, 0, None)])
    day3 = [FIRST + timedelta(days=2)]
    alone = detect.detect_events(chunk, levels, day3, PARAMS)
    assert alone["index"].to_list() == [early]
    warmed = detect.detect_events(chunk, levels, day3, PARAMS, warmup_days=DAY2)
    assert warmed["index"].to_list() == [after]  # 00:10 falls inside the 30-minute cooldown


def test_levels_within_a_tenth_of_a_percent_merge_into_one_event():
    arrays = flat_chunk(price=100.2)
    t = DAY + 9_000
    set_price(arrays, slice(t, t + 60), 99.9)  # breaks 100.00 and 100.05 together
    set_price(arrays, slice(t + 60, 2 * DAY), 99.2)  # later breaks 99.50 as well
    chunk = make_chunk(arrays)
    levels = level_rows(
        [
            ("prev_day", "low", 100.0, DAY, 2 * DAY),
            ("swing_4h", "low", 100.05, 0, None),
            ("round_number", "low", 99.5, 0, None),
        ]
    )
    events = detect.detect_events(chunk, levels, DAY2, PARAMS).sort("index")
    assert events["index"].to_list() == [t, t + 60]
    merged = events.row(0, named=True)
    assert merged["level_types"] == ["prev_day", "swing_4h"]
    assert (merged["n_levels_merged"], merged["level_price"]) == (2, 100.05)
    assert events.row(1, named=True)["level_types"] == ["round_number"]


def test_swing_levels_are_watched_for_seven_days_only():
    levels = level_rows(
        [("swing_4h", "low", 100.0, 0, None), ("round_number", "low", 50.0, 0, None)]
    )
    watched = detect.watched_levels(levels, PARAMS)
    t0 = parquet.day_start_ms(FIRST)
    swing, round_number = watched.sort("level_type", descending=True)["valid_until"].to_list()
    assert swing == t0 + 7 * DAY * 1000
    assert round_number == np.iinfo(np.int64).max


# ------------------------------------------------------------------- outcomes


def test_outcomes_for_a_down_break():
    arrays = flat_chunk(price=100.1)
    t = DAY + 10_000
    set_price(arrays, slice(t, t + 600), 99.95)  # the break
    set_price(arrays, slice(t + 600, t + 1_200), 99.0)  # low 10 minutes in
    set_price(arrays, slice(t + 1_200, 2 * DAY), 99.5)  # half recovered by the horizon
    chunk = make_chunk(arrays)
    extremes = outcomes.ForwardExtremes(chunk, (15, 60))
    index, down = np.array([t]), np.array([True])
    level, entry = np.array([100.0]), np.array([99.95])
    out = extremes.measure(index, down, level, entry, 60, 3_600)
    assert out["valid"][0]
    assert out["c_bps"][0] == pytest.approx(100.0)  # (100 - 99) / 100
    assert out["c_entry_bps"][0] == pytest.approx((99.95 - 99.0) / 99.95 * 1e4)
    assert out["retracement"][0] == pytest.approx(0.5)  # back to 99.5 of a 100 -> 99 move
    assert outcomes.time_to_extreme_min(chunk, t, True, 60) == pytest.approx(10.0)
    assert not outcomes.back_through_level(chunk, index, down, level, 15)[0]

    short = extremes.measure(index, down, level, entry, 15, 3_600)
    assert short["c_bps"][0] == pytest.approx(100.0)  # the low falls inside 15 minutes too
    assert short["retracement"][0] == pytest.approx(0.0)  # still at the low after 15 minutes


def test_outcomes_are_dropped_when_the_window_touches_an_invalid_day():
    arrays = flat_chunk(n_days=2)
    chunk = make_chunk(arrays)
    chunk.valid[:DAY] = False  # day 1 unusable
    extremes = outcomes.ForwardExtremes(chunk, (60,))
    index = np.array([DAY + 1_000, DAY + 4_000, 2 * DAY - 1_000])
    ones = np.full(3, 100.0)
    out = extremes.measure(index, np.full(3, True), ones, ones, 60, 3_600)
    assert out["valid"].tolist() == [False, True, False]  # look-back and horizon checked


def test_sigma_is_scaled_to_sixty_minutes():
    arrays = flat_chunk()
    t = DAY + 20_000
    steps = np.tile([1.001, 1 / 1.001], 30)  # alternating +10 bps and -10 bps minutes
    path = 100.0 * np.cumprod(steps)
    for minute in range(60):
        arrays["last_price"][t - 3_600 + minute * 60 : t - 3_600 + (minute + 1) * 60] = path[minute]
    chunk = make_chunk(arrays)
    returns = np.diff(np.log(np.concatenate(([100.0], path))))
    expected = np.std(returns, ddof=1) * np.sqrt(60) * 1e4
    assert outcomes.sigma_at(chunk, np.array([t]), 60)[0] == pytest.approx(expected)
    assert outcomes.compute_sigma(returns) == pytest.approx(expected)
    assert np.isnan(outcomes.sigma_at(chunk, np.array([100]), 60)[0])  # no hour of history


def test_labels():
    c = np.array([120.0, 120.0, 40.0, 40.0, 70.0])
    sigma = np.full(5, 100.0)
    beyond = np.array([True, False, True, False, True])
    back = np.array([False, True, True, False, True])
    labels = outcomes.assign_labels(c, sigma, beyond, back, PARAMS)
    assert labels.tolist() == ["cascade", "ambiguous", "reversal", "ambiguous", "ambiguous"]


# ------------------------------------------------------------- fixed-rule trade


def test_tape_walk_takes_ten_percent_of_same_side_volume():
    arrays = flat_chunk()
    arrays["sell_volume"][100:104] = [50.0, 0.0, 100.0, 1_000.0]
    arrays["sell_notional"] = arrays["sell_volume"] * 100.0
    arrays["sell_notional"][100:104] = [50 * 99.0, 0.0, 100 * 98.0, 1_000 * 97.0]
    chunk = make_chunk(arrays)
    fill = fixed_rule.tape_walk(chunk, 100, 20.0, sell=True, params=PARAMS)
    # 5 at 99, nothing, 10 at 98, then the last 5 at 97
    assert fill.price == pytest.approx((5 * 99 + 10 * 98 + 5 * 97) / 20)
    assert (fill.filled_share, fill.done_index) == (1.0, 103)

    arrays["sell_volume"][:] = 0.0
    assert fixed_rule.tape_walk(make_chunk(arrays), 100, 20.0, True, PARAMS).filled_share == 0.0


def test_tape_walk_that_completes_is_exactly_complete():
    """Rounding must not make a full fill look cut off: that would move the exit time."""
    rng = np.random.default_rng(0)
    arrays = flat_chunk(1)
    arrays["sell_volume"] = rng.exponential(250, DAY)
    chunk = make_chunk(arrays)
    for start in range(0, 40_000, 200):
        fill = fixed_rule.tape_walk(chunk, start, rng.uniform(900, 1_100), True, PARAMS)
        assert fill.filled_share == 1.0


def test_exit_signal_waits_for_the_retracement():
    arrays = flat_chunk()
    t = DAY + 1_000
    set_price(arrays, slice(t, t + 100), 99.95)
    set_price(arrays, slice(t + 100, t + 200), 99.0)  # continuation to 99
    set_price(arrays, slice(t + 200, t + 300), 99.4)  # gives back 40% of 100 -> 99
    set_price(arrays, slice(t + 300, 2 * DAY), 99.6)  # then 60%
    chunk = make_chunk(arrays)
    args = (chunk, t, t + 1, 100.0, True)
    assert fixed_rule.exit_signal_index(*args, 0.5, 3_600) == t + 300
    assert fixed_rule.exit_signal_index(*args, 0.25, 3_600) == t + 200
    assert fixed_rule.exit_signal_index(*args, fixed_rule.HOLD, 3_600) == t + 3_599
    assert fixed_rule.exit_signal_index(*args, 1.0, 3_600) == t + 3_599  # never back at 100


def test_simulated_short_pays_fees_impact_and_receives_funding():
    arrays = flat_chunk()
    t = DAY + 1_000
    set_price(arrays, slice(t, t + 600), 99.95)
    set_price(arrays, slice(t + 600, 2 * DAY), 99.0)
    arrays["buy_volume"][:] = 1e6
    arrays["sell_volume"][:] = 1e6  # deep market: fills in one second
    chunk = make_chunk(arrays)
    t0 = parquet.day_start_ms(FIRST)
    funding_at = np.array([t0 + (t + 1_800) * 1000])
    trade = fixed_rule.simulate_trade(
        chunk, t, 100.0, True, 50.0, fixed_rule.HOLD, PARAMS, funding_at, np.array([0.0002])
    )
    gross = (99.95 - 99.0) / 99.95 * 1e4
    assert trade["gross_bps"] == pytest.approx(gross)
    assert trade["funding_bps"] == pytest.approx(2.0)  # a short receives a positive rate
    quantity = PARAMS.capital_usd / 99.95
    impact = 1.0 * (50.0 / 1e4 * np.sqrt(24)) * np.sqrt(quantity / (2e6 * DAY)) * 1e4
    assert trade["impact_bps"] == pytest.approx(2 * impact)
    assert trade["net_bps"] == pytest.approx(gross - 10.0 - 2 * impact + 2.0)
    assert trade["exit_index"] == t + 3_600  # signal on the horizon's last second, fill next

    long = fixed_rule.simulate_trade(
        chunk, t, 100.0, False, 50.0, fixed_rule.HOLD, PARAMS, funding_at, np.array([0.0002])
    )
    assert long["gross_bps"] == pytest.approx(-gross) and long["funding_bps"] == pytest.approx(-2.0)


# ---------------------------------------------------------------------- proxy


def test_volume_zscore_uses_only_the_previous_day():
    rng = np.random.default_rng(0)
    volume = rng.exponential(5.0, 2 * DAY + 100)
    valid = np.ones(len(volume), dtype=bool)
    z = liquidation.aggressive_volume_zscore(volume, valid, DAY)
    assert np.isnan(z[:DAY]).all()  # no full look-back yet
    i = DAY + 5_000
    before = volume[i - DAY : i]
    assert z[i] == pytest.approx((volume[i] - before.mean()) / before.std())
    changed = volume.copy()
    changed[i + 1 :] *= 10  # the future must not move the score
    assert liquidation.aggressive_volume_zscore(changed, valid, DAY)[i] == pytest.approx(z[i])
    valid[i - 10] = False
    assert np.isnan(liquidation.aggressive_volume_zscore(volume, valid, DAY)[i])


def test_proxy_counts_only_when_open_interest_fell():
    arrays = flat_chunk()
    arrays["open_interest"][300:600] = 990.0  # falls across the first interval
    arrays["open_interest"][600:] = 995.0  # rises across the second
    chunk = make_chunk(arrays)
    change = liquidation.open_interest_change(chunk, np.array([10, 400]), 300)
    assert change == pytest.approx([-0.01, 995 / 990 - 1])
    proxy = liquidation.liquidation_proxy(
        np.array([4.0, 4.0, np.nan]), np.array([-0.01, 0.01, -0.01])
    )
    assert proxy[:2].tolist() == [4.0, 0.0] and np.isnan(proxy[2])


def test_snapshot_totals_and_validation_rule():
    snapshots = pl.DataFrame(
        {
            "time": [1_000, 1_000, 200_000, 301_000],
            "side": ["SELL", "SELL", "BUY", "SELL"],
            "last_fill_quantity": [5.0, 5.0, 2.0, 7.0],  # the first two rows are one repeat
        }
    )
    totals = liquidation.snapshot_totals(snapshots, 300)
    assert totals.to_dicts() == [
        {"ts_ms": 0, "side": "buy", "liquidated_qty": 2.0},
        {"ts_ms": 0, "side": "sell", "liquidated_qty": 5.0},
        {"ts_ms": 300_000, "side": "sell", "liquidated_qty": 7.0},
    ]
    rng = np.random.default_rng(1)
    qty = rng.exponential(1.0, 400)
    good = pl.DataFrame(
        {"symbol": ["A"] * 400, "proxy": qty + rng.normal(0, 0.1, 400), "liquidated_qty": qty}
    )
    bad = pl.DataFrame(
        {"symbol": ["A"] * 400, "proxy": rng.normal(0, 1, 400), "liquidated_qty": qty}
    )
    strong = liquidation.validate_proxy(good)
    assert strong.spearman_rho > 0.9 and strong.h2_input is liquidation.H2Input.PROXY
    weak = liquidation.validate_proxy(bad)
    assert abs(weak.spearman_rho) < 0.2 and weak.h2_input is liquidation.H2Input.OI_DROP


# ----------------------------------------------------------------- statistics


def test_day_block_bootstrap_matches_stacking_the_drawn_days():
    rng = np.random.default_rng(1)
    days = rng.integers(0, 30, 400)
    values = rng.normal(1.0, 2.0, 400)
    universe = np.unique(days)
    draws = np.random.default_rng(7).multinomial(
        len(universe), np.full(len(universe), 1 / len(universe)), size=200
    )
    for statistic, reduce in (("median", np.median), ("mean", np.mean)):
        fast = bootstrap.resample_statistic(values, days, days, 7, 200, statistic)
        slow = [
            reduce(values[np.concatenate([np.repeat(np.flatnonzero(days == d), k)
                                          for d, k in zip(universe, counts, strict=True)])])
            for counts in draws
        ]  # fmt: skip
        assert np.allclose(fast, slow)


def test_paired_difference_and_interval():
    rng = np.random.default_rng(2)
    days = rng.integers(0, 50, 600)
    a = rng.normal(1.0, 1.0, 600)
    shifted = bootstrap.paired_difference_ci(a + 0.5, days, a, days, 3, n_resamples=500)
    assert shifted.estimate == pytest.approx(0.5)
    assert shifted.lower == pytest.approx(0.5) and shifted.excludes_zero  # paired: no spread
    assert shifted.p_value == pytest.approx(1 / 500)
    same = bootstrap.paired_difference_ci(a, days, rng.normal(1.0, 1.0, 600), days, 3, 500)
    assert not same.excludes_zero and same.p_value > 0.05
    with pytest.raises(ValueError, match="not in day_universe"):
        bootstrap.resample_statistic(a, days, np.array([0, 1]), 0, 10)


def test_benjamini_hochberg():
    p = np.array([0.001, 0.02, 0.03, 0.5, np.nan, 0.04])
    # 5 tests at 10%: thresholds 0.02, 0.04, 0.06, 0.08, 0.10
    assert benjamini_hochberg(p).tolist() == [True, True, True, False, False, True]
    assert not benjamini_hochberg(np.array([0.2, 0.3, 0.9])).any()


def test_sequence_trades_keeps_one_position_per_asset():
    events = pl.DataFrame(
        {
            "event_id": ["a1", "a2", "a3", "b1"],
            "symbol": ["A", "A", "A", "B"],
            "ts_ms": [0, 500, 1_000, 500],
            "trade_net_bps_hold": [1.0, 2.0, 3.0, 4.0],
            "trade_exit_ts_ms_hold": [1_000, 2_000, 3_000, 900],
        }
    )
    taken = study.sequence_trades(events, "hold")
    assert taken["trade_net_bps_hold"].to_list() == [1.0, 3.0, 4.0]  # A's second trade overlaps


def test_sequence_trades_does_not_depend_on_the_order_of_tied_events():
    rows = [("a", 0, 5_000, 1.0), ("b", 0, 1_000, 2.0), ("c", 2_000, 3_000, 4.0)]
    table = pl.DataFrame(
        {
            "event_id": [r[0] for r in rows],
            "symbol": ["TESTUSDT"] * 3,
            "ts_ms": [r[1] for r in rows],
            "trade_exit_ts_ms_r25": [r[2] for r in rows],
            "trade_net_bps_r25": [r[3] for r in rows],
        }
    )
    for order in ([0, 1, 2], [1, 0, 2], [2, 1, 0]):
        assert study.sequence_trades(table[order], "r25")["event_id"].to_list() == ["a"]


def test_controls_match_hour_tercile_move_and_distance():
    hour_ms = 3_600_000
    events = pl.DataFrame(
        {
            "event_id": ["e1"],
            "ts_ms": [10 * DAY * 1000 + 5 * hour_ms],
            "sigma_bps": [50.0],
            "move_bps": [-40.0],
        }
    )
    base = 20 * DAY * 1000 + 5 * hour_ms
    rows = [
        (base, 5, 50.0, -42.0, 80.0),  # matches
        (base + DAY * 1000, 5, 50.0, -33.0, 80.0),  # matches (within 20%)
        (base + 2 * DAY * 1000, 6, 50.0, -40.0, 80.0),  # wrong hour
        (base + 3 * DAY * 1000, 5, 50.0, -55.0, 80.0),  # move too different
        (base + 4 * DAY * 1000, 5, 50.0, 40.0, 80.0),  # opposite direction
        (base + 5 * DAY * 1000, 5, 50.0, -40.0, 30.0),  # a level within 0.5%
        (10 * DAY * 1000 + 5 * hour_ms + 60_000, 5, 50.0, -40.0, 80.0),  # next to the event
    ]
    candidates = pl.DataFrame(
        rows, schema=["ts_ms", "hour", "sigma_bps", "move_bps", "level_distance_bps"], orient="row"
    ).with_columns(pl.lit("TESTUSDT").alias("symbol"))
    drawn = controls.draw_controls(events, candidates, 0, PARAMS)
    assert sorted(drawn["ts_ms"].to_list()) == [base, base + DAY * 1000]
    assert drawn["event_id"].unique().to_list() == ["e1"]
    again = controls.draw_controls(events, candidates, 0, PARAMS)
    assert again["ts_ms"].to_list() == drawn["ts_ms"].to_list()  # seeded


# ------------------------------------------------------------- end to end, CLI


def synthetic_days(n_days: int, seed: int) -> list[pl.DataFrame]:
    """Random-walk 1-second days around 100 with trades in most seconds."""
    rng = np.random.default_rng(seed)
    n = n_days * DAY
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.00012, n)))
    traded = rng.random(n) < 0.6
    high = np.where(traded, price * (1 + np.abs(rng.normal(0, 0.00005, n))), np.nan)
    low = np.where(traded, price * (1 - np.abs(rng.normal(0, 0.00005, n))), np.nan)
    buy = np.where(traded, rng.exponential(500.0, n), 0.0)
    sell = np.where(traded, rng.exponential(500.0, n), 0.0)
    interest = 1_000 + np.cumsum(rng.normal(0, 0.01, n))
    frames = []
    for d in range(n_days):
        part = slice(d * DAY, (d + 1) * DAY)
        start = parquet.day_start_ms(FIRST + timedelta(days=d))
        frames.append(
            pl.DataFrame(
                {
                    "ts_ms": start + np.arange(DAY) * 1000,
                    "buy_volume": buy[part],
                    "sell_volume": sell[part],
                    "buy_notional": buy[part] * price[part],
                    "sell_notional": sell[part] * price[part],
                    "trade_count": traded[part].astype(np.int64),
                    "last_price": price[part],
                    "high_price": high[part],
                    "low_price": low[part],
                    "open_interest": interest[part],
                    "funding_rate": np.full(DAY, 0.0001),
                }
            )
        )
    return frames


def write_study_inputs(work: Path, n_days: int) -> None:
    frames = synthetic_days(n_days, seed=5)
    base = work / "processed" / "um"
    stats = []
    minute_bars = []
    for d, frame in enumerate(frames):
        day = FIRST + timedelta(days=d)
        parquet.write_parquet(
            frame, base / "one_second" / "symbol=TESTUSDT" / f"date={day}" / "part.parquet"
        )
        stats.append(
            {
                "symbol": "TESTUSDT", "date": day, "row_count": 1, "first_ts_ms": 0,
                "last_ts_ms": 0, "first_agg_trade_id": 0, "last_agg_trade_id": 0,
                "last_price": 100.0, "gaps_over_60s": 0, "max_gap_seconds": 0.0,
                "duplicate_trade_ids": 0, "price_outliers": 0, "missing_agg_trade_ids": 0,
                "duplicate_rows_removed": 0,
            }
        )  # fmt: skip
        minute_bars.append(
            frame.group_by((pl.col("ts_ms") // 60_000 * 60_000).alias("open_time_ms"))
            .agg(
                pl.col("last_price").first().alias("open"),
                pl.col("high_price").max().alias("high"),
                pl.col("low_price").min().alias("low"),
                pl.col("last_price").last().alias("close"),
            )
            .with_columns((pl.col("open_time_ms") + 59_999).alias("close_time_ms"))
        )
    parquet.write_parquet(
        quality.day_stats_frame(stats),
        work / "processed" / "_quality" / "um" / "TESTUSDT" / "2022-01.parquet",
    )
    klines = pl.concat(minute_bars).sort("open_time_ms")
    levels = build_level_table(
        klines, "TESTUSDT", round_number_step=5.0, round_number_max_multiple=100
    )
    parquet.write_parquet(levels, base / "levels" / "symbol=TESTUSDT" / "levels.parquet")


def study_config(tmp_path: Path) -> Path:
    source = Path(__file__).resolve().parents[1] / "configs"
    target = tmp_path / "configs"
    target.mkdir()
    for path in source.glob("*.yaml"):
        target.joinpath(path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    assets = target / "assets.yaml"
    text = assets.read_text(encoding="utf-8")
    block = "symbols:\n  - symbol: TESTUSDT\n    round_number_step: 5\n\n"
    assets.write_text(
        text[: text.index("symbols:")] + block + text[text.index("window:") :], encoding="utf-8"
    )
    return target


def test_detect_events_and_event_study_end_to_end(tmp_path):
    work = tmp_path / "work"
    write_study_inputs(work, n_days=10)
    config = study_config(tmp_path)
    common = ["--work-dir", str(work), "--config-dir", str(config)]

    built = runner.invoke(
        app, ["detect-events", "--start", "2022-01-01", "--end", "2022-01-09", *common]
    )
    assert built.exit_code == 0, built.output
    assert "built TESTUSDT events 2022-01" in built.output
    events = pl.read_parquet(
        work / "processed" / "um" / "events" / "symbol=TESTUSDT" / "month=2022-01" / "part.parquet"
    )
    assert events.height > 20
    assert set(events["direction"]) == {"down", "up"}
    assert (events["c_bps_60"] >= 5.0 - 1e-9).all()  # at least the break buffer, from the level
    assert (events["c_entry_bps_60"] >= -1e-9).all()
    assert events["ts_ms"].min() >= parquet.day_start_ms(FIRST) + 3_600_000  # needs an hour back
    last_allowed = parquet.day_start_ms(date(2022, 1, 10))
    assert (events["ts_ms"] + 3_600_000 <= last_allowed).all()  # 60-minute horizon stays inside
    assert (
        events.filter(pl.col("c_bps_240").is_not_nan())["ts_ms"].max() + 14_400_000 <= last_allowed
    )

    again = runner.invoke(
        app, ["detect-events", "--start", "2022-01-01", "--end", "2022-01-09", *common]
    )
    assert "skipped TESTUSDT events 2022-01" in again.output

    out = tmp_path / "reports"
    result = runner.invoke(app, ["event-study", "--resamples", "200", "--out", str(out), *common])
    assert result.exit_code == 0, result.output
    stage = out / "stage2"
    for name in ("rq1.csv", "horizons.csv", "rq4.csv", "fixed_rule.csv", "event_counts.csv",
                 "labels.csv", "fixed_rule_choice.csv", "rq1_events_vs_controls.png",
                 "rq4_effect_size.png", "fixed_rule_cumulative.png", "README.md"):  # fmt: skip
        assert (stage / name).exists(), name
    rq1 = pl.read_csv(stage / "rq1.csv")
    pooled = rq1.filter(pl.col("scope") == "pooled").row(0, named=True)
    assert pooled["n_events"] > 0 and pooled["n_controls"] > 0
    assert pooled["ci_lower"] <= pooled["difference"] <= pooled["ci_upper"]
    summary = (stage / "README.md").read_text(encoding="utf-8")
    assert "RQ1 pass criterion" in summary and "below the 300-event minimum" in result.output


def test_stage_two_refuses_to_read_the_holdout(tmp_path):
    result = runner.invoke(
        app, ["detect-events", "--end", "2026-06-01", "--work-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "holdout" in result.output
