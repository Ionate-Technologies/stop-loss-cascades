"""Trading metrics (PRD Stage 2; exploit gap Stage 5).

Net return, annualised Sharpe and Sortino ratios, maximum drawdown, hit rate, and the
exploit gap: the naive-trained policy's net return on the naive backtester minus its
net return on the hardened backtester. Every reported trading number comes from the
hardened backtester.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def net_return_bps(trade_pnl_bps: np.ndarray) -> float:
    """Total net return in basis points of reference capital, after costs."""
    raise NotImplementedError("TODO(Stage 2): net return in bps")


def sharpe_ratio(period_returns: np.ndarray, periods_per_year: float) -> float:
    """Annualised Sharpe ratio."""
    raise NotImplementedError("TODO(Stage 2): annualised Sharpe")


def sortino_ratio(period_returns: np.ndarray, periods_per_year: float) -> float:
    """Annualised Sortino ratio (downside deviation)."""
    raise NotImplementedError("TODO(Stage 2): annualised Sortino")


def max_drawdown(equity: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of an equity curve, as a positive fraction."""
    raise NotImplementedError("TODO(Stage 2): maximum drawdown")


def hit_rate(trade_pnl_bps: np.ndarray) -> float:
    """Share of trades with positive net P&L."""
    raise NotImplementedError("TODO(Stage 2): hit rate")


def exploit_gap(naive_on_naive_bps: float, naive_on_hardened_bps: float) -> float:
    """Exploit gap = naive-trained net return on naive minus on hardened backtester."""
    raise NotImplementedError("TODO(Stage 5): exploit gap")
