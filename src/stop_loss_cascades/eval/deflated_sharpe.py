"""Deflated Sharpe Ratio (PRD Stage 6).

Adjusts the best run's Sharpe ratio for the number of configurations tried (read from
``runs/registry.parquet``), the skewness and kurtosis of returns and the sample
length. The write-up reports the number tried and the DSR of the best one.
"""

from __future__ import annotations


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe ratio among ``n_trials`` unskilled trials."""
    raise NotImplementedError("TODO(Stage 6): expected maximum Sharpe under the null")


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
    raise NotImplementedError("TODO(Stage 6): Deflated Sharpe Ratio")
