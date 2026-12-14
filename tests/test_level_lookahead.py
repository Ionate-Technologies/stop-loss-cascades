"""Level lookahead test (PRD Stage 1 acceptance criterion; Stage 3 flag lookahead_levels)."""

from __future__ import annotations

import polars as pl
import pytest

from stop_loss_cascades.levels.build import build_level_table, levels_as_of

MINUTE_MS = 60_000
DAY_MS = 86_400_000
SYMBOL = "BTCUSDT"


def _synthetic_klines(n_days: int = 3) -> pl.DataFrame:
    """A few days of deterministic 1m klines on a saw-tooth price path."""
    n = n_days * 1440
    open_time = [i * MINUTE_MS for i in range(n)]
    close = [30_000.0 + 50.0 * ((i * 7) % 61) for i in range(n)]
    return pl.DataFrame(
        {
            "open_time_ms": open_time,
            "open": close,
            "high": [c + 10.0 for c in close],
            "low": [c - 10.0 for c in close],
            "close": close,
            "close_time_ms": [t + MINUTE_MS - 1 for t in open_time],
        }
    )


@pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="Stage 1: level construction not implemented yet",
)
def test_levels_identical_when_built_on_truncated_klines() -> None:
    """For every timestamp t in a grid over the fixture window, the set of levels
    returned for t when the level table is built from klines truncated at t is
    identical (same type, side, price, available_from) to the set returned for t from
    the level table built on the full data.
    """
    klines = _synthetic_klines()
    full_table = build_level_table(klines, SYMBOL)
    key = ["level_type", "side", "price", "available_from"]

    for t in range(DAY_MS, 3 * DAY_MS, 6 * 60 * MINUTE_MS):
        truncated = klines.filter(pl.col("close_time_ms") <= t)
        from_truncated = levels_as_of(build_level_table(truncated, SYMBOL), t)
        from_full = levels_as_of(full_table, t)
        assert from_truncated.select(key).sort(key).equals(from_full.select(key).sort(key)), t
