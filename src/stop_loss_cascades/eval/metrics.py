"""Trading metrics (PRD evaluation protocol).

Results are in basis points of a fixed reference account, so returns add up and are not
compounded. Ratios use daily results and 365 days a year, because crypto trades daily.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student

DAYS_PER_YEAR = 365.0


def sharpe_ratio(period_returns: np.ndarray, periods_per_year: float = DAYS_PER_YEAR) -> float:
    """Annualised Sharpe ratio; NaN without variation."""
    r = np.asarray(period_returns, dtype=float)
    spread = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / spread * np.sqrt(periods_per_year)) if spread > 0 else float("nan")


def sortino_ratio(period_returns: np.ndarray, periods_per_year: float = DAYS_PER_YEAR) -> float:
    """Annualised Sortino ratio: mean over the root mean square of the losses."""
    r = np.asarray(period_returns, dtype=float)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) if len(r) else 0.0
    return float(r.mean() / downside * np.sqrt(periods_per_year)) if downside > 0 else float("nan")


def max_drawdown(period_returns: np.ndarray) -> float:
    """Largest fall of the cumulative result from its running peak (start included)."""
    equity = np.concatenate(([0.0], np.cumsum(np.asarray(period_returns, dtype=float))))
    return float((np.maximum.accumulate(equity) - equity).max())


def seed_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean over seeds with its t interval; NaN bounds with fewer than two seeds."""
    v = np.asarray(values, dtype=float)
    mean = float(v.mean())
    if len(v) < 2:
        return mean, float("nan"), float("nan")
    half = student.ppf((1 + confidence) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return mean, mean - half, mean + half
