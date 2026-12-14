"""Feature leakage test (PRD Stage 4 acceptance criterion)."""

from __future__ import annotations

import polars as pl
import pytest

from stop_loss_cascades.features.build import build_event_features

LATENCY_MS = 250
SYMBOL = "BTCUSDT"


def _synthetic_inputs() -> tuple[list[dict[str, object]], pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """A tiny tape, 1-second table and level table around two break events."""
    trade_ts = [i * 500 for i in range(0, 7_200)]
    prices = [30_000.0 - 0.5 * (i % 400) for i in range(len(trade_ts))]
    trades = pl.DataFrame(
        {
            "agg_trade_id": list(range(len(trade_ts))),
            "ts_ms": trade_ts,
            "price": prices,
            "qty": [0.1] * len(trade_ts),
            "is_buyer_maker": [i % 3 == 0 for i in range(len(trade_ts))],
        }
    )
    seconds = list(range(0, 3_600))
    one_second = pl.DataFrame(
        {
            "ts_ms": [s * 1000 for s in seconds],
            "buy_volume": [0.1] * len(seconds),
            "sell_volume": [0.2] * len(seconds),
            "last_price": [30_000.0 - 0.5 * (s % 200) for s in seconds],
            "open_interest": [1_000.0] * len(seconds),
            "funding_rate": [0.0001] * len(seconds),
        }
    )
    levels = pl.DataFrame(
        {
            "symbol": [SYMBOL, SYMBOL],
            "level_type": ["round_number", "prev_day"],
            "side": ["low", "low"],
            "price": [29_900.0, 29_950.0],
            "available_from": [0, 0],
        }
    )
    events = [
        {
            "symbol": SYMBOL,
            "break_ts_ms": 1_800_000,
            "direction": "down",
            "level_price": 29_900.0,
            "level_types": ("round_number",),
        },
        {
            "symbol": SYMBOL,
            "break_ts_ms": 2_700_000,
            "direction": "down",
            "level_price": 29_950.0,
            "level_types": ("prev_day",),
        },
    ]
    return events, trades, one_second, levels


@pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="Stage 4: feature construction not implemented yet",
)
def test_features_unchanged_when_future_data_deleted() -> None:
    """For every event, the feature vector computed from the full dataset is identical
    to the one computed after deleting all data after break time + 250 ms.
    """
    events, trades, one_second, levels = _synthetic_inputs()

    for event in events:
        cutoff = int(event["break_ts_ms"]) + LATENCY_MS  # type: ignore[call-overload]
        full = build_event_features(event, trades, one_second, levels)
        truncated = build_event_features(
            event,
            trades.filter(pl.col("ts_ms") <= cutoff),
            one_second.filter(pl.col("ts_ms") <= cutoff),
            levels.filter(pl.col("available_from") <= cutoff),
        )
        assert full == truncated
