"""Outcome measures and labels (PRD Stage 2).

For a down-break (mirrored for up-breaks), in basis points of the level price:
continuation C = level minus the lowest trade within the horizon; time to extreme =
minutes from the break to that low; retracement = share of C recovered by the end of
the horizon; sigma = realised volatility of 1-minute returns over the 60 minutes
before the break, scaled to 60 minutes. Primary horizon 60 minutes; sensitivity
5, 15 and 240. Labels: cascade, reversal, ambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import polars as pl

PRIMARY_HORIZON_MINUTES = 60
SENSITIVITY_HORIZONS_MINUTES: tuple[int, ...] = (5, 15, 240)


class Label(StrEnum):
    """Classifier labels; ambiguous events are excluded from training."""

    CASCADE = "cascade"
    REVERSAL = "reversal"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class Outcome:
    """Outcome measures for one event at one horizon."""

    continuation_bps: float
    time_to_extreme_min: float
    retracement: float
    sigma_bps: float


def compute_sigma(one_minute_returns: pl.Series) -> float:
    """Realised volatility of 1-minute returns over the 60 minutes before the break.

    Returns:
        Volatility scaled to 60 minutes (sigma unit), in basis points.
    """
    raise NotImplementedError("TODO(Stage 2): realised 1-minute volatility scaled to 60 minutes")


def compute_outcomes(
    events: pl.DataFrame, trades: pl.LazyFrame, horizon_minutes: int = PRIMARY_HORIZON_MINUTES
) -> pl.DataFrame:
    """Continuation, time to extreme, retracement and sigma for each event.

    Continuation is the level minus the lowest trade within the horizon (mirrored for
    up-breaks), in bps of the level price; retracement is the share of it recovered
    by the horizon end.
    """
    raise NotImplementedError("TODO(Stage 2): continuation, time to extreme, retracement")


def assign_labels(outcomes: pl.DataFrame) -> pl.DataFrame:
    """Add the ``label`` column.

    Cascade: C >= 1.0 sigma and price at the horizon is still beyond the level.
    Reversal: price trades back through the level within 15 minutes and C < 0.5 sigma.
    Ambiguous: everything else.
    """
    raise NotImplementedError("TODO(Stage 2): cascade / reversal / ambiguous labelling")
