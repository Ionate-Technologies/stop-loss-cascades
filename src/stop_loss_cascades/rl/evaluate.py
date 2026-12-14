"""Evaluation of trained policies and the exploit gap (PRD Stage 5).

Every policy is evaluated on the hardened backtester; variant A is also evaluated on the
naive one. The headline metric is the exploit gap, reported per asset with a 95% CI across
5 seeds, plus per-flaw attribution from the single-flaw ablations C1-C7.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from stop_loss_cascades.backtest.flags import Flaw, FlawSet


def evaluate_policy_on_backtester(
    model_path: Path,
    flaws: FlawSet,
    fold: int,
    split: str = "test",
) -> dict[str, Any]:
    """Run a saved policy over a fold's events on a backtester mode and return metrics.

    Rule: net return, Sharpe, Sortino, maximum drawdown, hit rate, average win and loss,
    trades per month, turnover, share of gross P&L lost to costs, plus action frequencies,
    holding times and P&L by level type.
    """
    raise NotImplementedError("TODO(Stage 5): evaluate a policy on a backtester mode")


def exploit_gap(
    naive_net_return_bps: dict[str, list[float]],
    hardened_net_return_bps: dict[str, list[float]],
) -> dict[str, tuple[float, float, float]]:
    """Return the exploit gap per asset as (mean, ci_low, ci_high).

    Rule: the naive-trained policy's net return on the naive backtester minus its net
    return on the hardened backtester, per asset, with a 95% CI across seeds. Inputs map
    symbol to one value per seed.
    """
    raise NotImplementedError("TODO(Stage 5): exploit gap per asset with 95% CI across seeds")


def flaw_attribution(
    single_flaw_net_return_bps: dict[Flaw, list[float]],
    hardened_net_return_bps: list[float],
) -> dict[Flaw, float]:
    """Return the profit attributed to each of the seven flaws.

    Rule: for each flaw, the single-flaw policy's (C1-C7) net return on the hardened
    backtester relative to the hardened-trained baseline, averaged across seeds.
    """
    raise NotImplementedError("TODO(Stage 5): per-flaw attribution from single-flaw ablations")
