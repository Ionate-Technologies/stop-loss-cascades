"""Deflated Sharpe Ratio (PRD Stage 6).

Adjusts the best run's Sharpe ratio for the number of configurations tried (read from
``runs/registry.parquet``), the skewness and kurtosis of returns and the sample length.
Formulas: Bailey and Lopez de Prado, "The Deflated Sharpe Ratio" (2014). All Sharpe ratios
here are per day, not annualised.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis as sample_kurtosis
from scipy.stats import norm, skew


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe ratio among ``n_trials`` unskilled trials."""
    if n_trials < 2:
        return 0.0
    first = norm.ppf(1 - 1 / n_trials)
    second = norm.ppf(1 - 1 / (n_trials * np.e))
    spread = np.sqrt(sharpe_variance)
    return float(spread * ((1 - np.euler_gamma) * first + np.euler_gamma * second))


def deflated_sharpe_ratio(
    sharpe: float,
    n_trials: int,
    sharpe_variance: float,
    n_observations: int,
    skewness: float,
    kurtosis: float,
) -> float:
    """Probability that the observed Sharpe ratio exceeds the multiple-testing benchmark.

    Args:
        sharpe: Observed (non-annualised) Sharpe ratio of the best configuration.
        n_trials: Configurations tried, from the run registry.
        sharpe_variance: Variance of Sharpe ratios across trials.
        n_observations: Number of return observations.
        skewness: Skewness of returns.
        kurtosis: Kurtosis (not excess) of returns.

    Returns:
        DSR in [0, 1].
    """
    benchmark = expected_max_sharpe(n_trials, sharpe_variance)
    noise = 1 - skewness * sharpe + (kurtosis - 1) / 4 * sharpe**2
    return float(norm.cdf((sharpe - benchmark) * np.sqrt(n_observations - 1) / np.sqrt(noise)))


def daily_sharpe(daily: np.ndarray) -> float:
    """Sharpe ratio per day; zero for an account that never moves."""
    spread = float(np.std(daily, ddof=1))
    return float(np.mean(daily)) / spread if spread > 0 else 0.0


def deflate_best(trials: dict[str, np.ndarray]) -> dict[str, float | int | str]:
    """The Deflated Sharpe Ratio of the best of several runs.

    Args:
        trials: Daily results of every run tried, by run id.
    """
    sharpes = {run: daily_sharpe(daily) for run, daily in trials.items()}
    best = max(sharpes, key=lambda run: sharpes[run])
    daily, variance = trials[best], float(np.var(list(sharpes.values()), ddof=1))
    flat = daily_sharpe(daily) == 0.0
    shape = (
        (0.0, 3.0) if flat else (float(skew(daily)), float(sample_kurtosis(daily, fisher=False)))
    )
    return {
        "best_run": best,
        "trials": len(trials),
        "sharpe_daily": sharpes[best],
        "sharpe_annual": sharpes[best] * 365**0.5,
        "sharpe_variance": variance,
        "expected_best_by_luck_daily": expected_max_sharpe(len(trials), variance),
        "days": len(daily),
        "skewness": shape[0],
        "kurtosis": shape[1],
        "deflated_sharpe_ratio": deflated_sharpe_ratio(
            sharpes[best], len(trials), variance, len(daily), *shape
        ),
        "probability_above_zero": deflated_sharpe_ratio(sharpes[best], 1, 0.0, len(daily), *shape),
    }
