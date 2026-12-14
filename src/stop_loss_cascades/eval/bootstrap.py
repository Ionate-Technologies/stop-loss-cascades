"""Day-block bootstrap (PRD Stage 2).

95% confidence intervals by resampling whole UTC days with replacement, 10,000
resamples, so intra-day dependence between events is preserved.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

N_RESAMPLES = 10_000
CONFIDENCE = 0.95


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with its bootstrap confidence interval."""

    estimate: float
    lower: float
    upper: float

    @property
    def excludes_zero(self) -> bool:
        """True when the interval does not contain zero."""
        return self.lower > 0.0 or self.upper < 0.0


def day_block_bootstrap(
    values: np.ndarray,
    day_ids: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    seed: int,
    n_resamples: int = N_RESAMPLES,
    confidence: float = CONFIDENCE,
) -> Interval:
    """Percentile CI of ``statistic`` under day-block resampling.

    Args:
        values: One value per event (or per control).
        day_ids: UTC day index per value; days are the resampling blocks.
        statistic: Reduces a resampled array to a number (e.g. the median).
        seed: Seed for reproducibility.
        n_resamples: Number of resamples (10,000).
        confidence: Interval level (0.95).
    """
    raise NotImplementedError("TODO(Stage 2): day-block bootstrap, 10,000 resamples")


def paired_difference_ci(
    a: np.ndarray,
    a_days: np.ndarray,
    b: np.ndarray,
    b_days: np.ndarray,
    seed: int,
    n_resamples: int = N_RESAMPLES,
) -> Interval:
    """Bootstrap CI for the difference of medians (e.g. events vs controls, AVAX vs BTC)."""
    raise NotImplementedError("TODO(Stage 2): day-block bootstrap CI for a difference")
