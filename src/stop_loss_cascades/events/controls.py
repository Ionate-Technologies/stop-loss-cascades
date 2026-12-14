"""Matched control moments (PRD Stage 2).

For each event, draw up to 5 control moments: same asset, same hour of day, same
sigma tercile, a price move of the same size over the same 60-minute look-back, and
no level within 0.5%. RQ1 compares events against these controls.
"""

from __future__ import annotations

import polars as pl

MAX_CONTROLS_PER_EVENT = 5
NO_LEVEL_DISTANCE = 0.005
"""A control must have no level within 0.5% of its price."""


def draw_controls(
    events: pl.DataFrame,
    one_second: pl.LazyFrame,
    levels: pl.DataFrame,
    seed: int,
    max_controls: int = MAX_CONTROLS_PER_EVENT,
) -> pl.DataFrame:
    """Draw up to 5 matched control moments per event.

    Matching: same asset, same hour of day, same sigma tercile, same-size price move
    over the same 60-minute look-back, no level within 0.5%.

    Args:
        events: The event table with sigma and look-back move per event.
        one_second: 1-second aggregate table to draw candidate moments from.
        levels: Level table, used for the 0.5% exclusion.
        seed: Seed for reproducible draws.
        max_controls: Cap per event.

    Returns:
        Frame of controls keyed by ``event_id``; events with no match get no rows.
    """
    raise NotImplementedError("TODO(Stage 2): draw up to 5 matched controls per event")
