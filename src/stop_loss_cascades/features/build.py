"""Feature table at each break (PRD Stage 4).

Features use only data before the break time plus the 250 ms latency: no trade,
1-second bucket or level dated after ``break_ts_ms + 250`` may influence any value.
The Stage 4 acceptance test deletes all later data and requires identical features.
The same features feed the RL observation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

LATENCY_MS = 250
"""Information cut-off after the break timestamp."""


def feature_cutoff_ms(break_ts_ms: int) -> int:
    """Latest timestamp whose data may enter features: ``break_ts_ms + 250``."""
    raise NotImplementedError("TODO(Stage 4): feature information cut-off at break + 250 ms")


def build_event_features(
    event: Mapping[str, Any],
    trades: pl.DataFrame,
    one_second: pl.DataFrame,
    levels: pl.DataFrame,
    *,
    funding: pl.DataFrame | None = None,
) -> dict[str, float]:
    """Compute the feature vector for one break event.

    Args:
        event: Event row; needs ``symbol``, ``break_ts_ms``, ``direction``,
            ``level_price`` and ``level_types``.
        trades: aggTrades; only rows with ``ts_ms <= break_ts_ms + 250`` may be used.
        one_second: 1-second aggregate table, same restriction.
        levels: Level table; only rows with ``available_from <= break_ts_ms + 250``.
        funding: Optional funding history, same restriction.

    Returns:
        Feature name to value (level context, price returns, flow, regime). Must be
        identical to the result on data truncated at break time + 250 ms.
    """
    raise NotImplementedError(
        "TODO(Stage 4): single-event feature vector using data <= break+250ms"
    )


def build_feature_table(
    events: pl.DataFrame,
    trades: pl.LazyFrame,
    one_second: pl.LazyFrame,
    levels: pl.DataFrame,
) -> pl.DataFrame:
    """Feature table with one row per event, plus the label for classifier training."""
    raise NotImplementedError("TODO(Stage 4): feature table over all events")
