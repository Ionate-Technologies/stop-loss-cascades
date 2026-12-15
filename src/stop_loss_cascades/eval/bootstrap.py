"""Day-block bootstrap (PRD Stage 2).

95% confidence intervals by resampling whole UTC days with replacement, 10,000
resamples, so intra-day dependence between events is preserved.

A resample is a count per day (how many times the day was drawn). Statistics are
computed from those counts as weights, which is the same as stacking the drawn days
but far cheaper. Two series resampled with the same seed over the same set of days
get the same draws, so differences between them (events against controls, one asset
against another) are paired.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_RESAMPLES = 10_000
CONFIDENCE = 0.95
_BATCH_CELLS = 20_000_000


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with its bootstrap confidence interval."""

    estimate: float
    lower: float
    upper: float
    p_value: float | None = None
    """Two-sided bootstrap p-value against zero, where it was computed."""

    @property
    def excludes_zero(self) -> bool:
        """True when the interval does not contain zero."""
        return self.lower > 0.0 or self.upper < 0.0


def _point(values: np.ndarray, statistic: str) -> float:
    if len(values) == 0:
        return float("nan")
    return float(np.median(values) if statistic == "median" else np.mean(values))


def resample_statistic(
    values: np.ndarray,
    day_ids: np.ndarray,
    day_universe: np.ndarray,
    seed: int,
    n_resamples: int = N_RESAMPLES,
    statistic: str = "median",
) -> np.ndarray:
    """The statistic of ``values`` under each day-block resample.

    Args:
        values: One value per observation.
        day_ids: Day of each observation.
        day_universe: Every day that can be drawn. Pass the same array (and seed) for
            two series to resample them together.
        seed: Seed for reproducibility.
        n_resamples: Number of resamples.
        statistic: ``"median"`` or ``"mean"``.

    Returns:
        Array of length ``n_resamples``; NaN where a resample drew no observation.
    """
    if statistic not in ("median", "mean"):
        raise ValueError(f"unknown statistic {statistic!r}")
    values = np.asarray(values, dtype=float)
    universe = np.unique(np.asarray(day_universe))
    position = np.searchsorted(universe, np.asarray(day_ids))
    if len(values) and (
        position.max() >= len(universe) or not np.array_equal(universe[position], day_ids)
    ):
        raise ValueError("day_ids holds a day that is not in day_universe")
    rng = np.random.default_rng(seed)
    n_days = len(universe)
    out = np.full(n_resamples, np.nan)
    if len(values) == 0 or n_days == 0:
        return out

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_days = position[order]
    day_sum = np.bincount(position, weights=values, minlength=n_days)
    day_n = np.bincount(position, minlength=n_days).astype(float)

    batch = max(1, min(n_resamples, _BATCH_CELLS // max(len(values), n_days)))
    probabilities = np.full(n_days, 1.0 / n_days)
    for start in range(0, n_resamples, batch):
        size = min(batch, n_resamples - start)
        counts = rng.multinomial(n_days, probabilities, size=size)
        if statistic == "mean":
            total = counts @ day_n
            with np.errstate(invalid="ignore", divide="ignore"):
                out[start : start + size] = np.where(total > 0, (counts @ day_sum) / total, np.nan)
            continue
        cumulative = np.cumsum(counts[:, sorted_days], axis=1, dtype=np.int64)
        total = cumulative[:, -1]
        rows = np.arange(size)
        lower_rank = (total + 1) // 2
        upper_rank = (total + 2) // 2
        lower = (cumulative >= lower_rank[:, None]).argmax(axis=1)
        upper = (cumulative >= upper_rank[:, None]).argmax(axis=1)
        medians = (sorted_values[lower] + sorted_values[upper]) / 2.0
        out[start : start + size] = np.where(total[rows] > 0, medians, np.nan)
    return out


def interval_from(
    estimate: float, resamples: np.ndarray, confidence: float = CONFIDENCE, with_p: bool = False
) -> Interval:
    """Percentile interval (and optionally a two-sided p-value against zero)."""
    usable = resamples[np.isfinite(resamples)]
    if len(usable) == 0 or not np.isfinite(estimate):
        return Interval(estimate, float("nan"), float("nan"), None)
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(usable, [tail, 1.0 - tail])
    p_value = None
    if with_p:
        below = np.mean(usable <= 0.0)
        above = np.mean(usable >= 0.0)
        p_value = float(min(1.0, max(2.0 * min(below, above), 1.0 / len(usable))))
    return Interval(float(estimate), float(lower), float(upper), p_value)


def day_block_bootstrap(
    values: np.ndarray,
    day_ids: np.ndarray,
    seed: int,
    statistic: str = "median",
    n_resamples: int = N_RESAMPLES,
    confidence: float = CONFIDENCE,
) -> Interval:
    """Percentile CI of a statistic under day-block resampling.

    Args:
        values: One value per event (or per control).
        day_ids: UTC day index per value; days are the resampling blocks.
        seed: Seed for reproducibility.
        statistic: ``"median"`` or ``"mean"``.
        n_resamples: Number of resamples (10,000).
        confidence: Interval level (0.95).
    """
    values = np.asarray(values, dtype=float)
    resamples = resample_statistic(values, day_ids, day_ids, seed, n_resamples, statistic)
    return interval_from(_point(values, statistic), resamples, confidence, with_p=True)


def paired_difference_ci(
    a: np.ndarray,
    a_days: np.ndarray,
    b: np.ndarray,
    b_days: np.ndarray,
    seed: int,
    n_resamples: int = N_RESAMPLES,
    statistic: str = "median",
    confidence: float = CONFIDENCE,
) -> Interval:
    """Bootstrap CI for ``statistic(a) - statistic(b)`` (e.g. events vs controls).

    Days are drawn once per resample from the union of both series' days, so the two
    sides of the difference share their draws. The p-value is two-sided against zero.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    universe = np.union1d(np.asarray(a_days), np.asarray(b_days))
    resampled_a = resample_statistic(a, a_days, universe, seed, n_resamples, statistic)
    resampled_b = resample_statistic(b, b_days, universe, seed, n_resamples, statistic)
    estimate = _point(a, statistic) - _point(b, statistic)
    return interval_from(estimate, resampled_a - resampled_b, confidence, with_p=True)
