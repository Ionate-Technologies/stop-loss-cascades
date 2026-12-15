"""Statistics of the Stage 3 fixed-rule runs: scenarios and the match with Stage 2."""

from __future__ import annotations

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.reconcile import Step
from stop_loss_cascades.eval import bootstrap
from stop_loss_cascades.events.study import ALL, StudySettings, day_of

PARTS = ("gross_bps", "fee_bps", "impact_bps", "funding_bps")


def one_position_at_a_time(trades: pl.DataFrame) -> pl.DataFrame:
    """Per scenario and asset, skip an event that starts before the last trade has closed.

    Events in the same second go in ``event_id`` order.
    """
    kept: list[int] = []
    ordered = trades.with_row_index("row").sort("scenario", "symbol", "ts_ms", "event_id")
    for _, rows in ordered.group_by("scenario", "symbol", maintain_order=True):
        free_at = -1
        for row, ts, closes in zip(rows["row"], rows["ts_ms"], rows["exit_ts_ms"], strict=True):
            if ts >= free_at:
                kept.append(row)
                free_at = closes
    return trades[sorted(kept)]


def _by_symbol(trades: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
    symbols = sorted(trades["symbol"].unique().to_list())
    return [(ALL, trades), *((s, trades.filter(pl.col("symbol") == s)) for s in symbols)]


def scenario_table(trades: pl.DataFrame, settings: StudySettings) -> pl.DataFrame:
    """Mean result per trade for every scenario, pooled and per asset, with its CI."""
    rows = []
    for name in trades["scenario"].unique(maintain_order=True).to_list():
        for symbol, own in _by_symbol(trades.filter(pl.col("scenario") == name)):
            net = own["net_bps"].to_numpy()
            interval = bootstrap.day_block_bootstrap(
                net, day_of(own["ts_ms"]), settings.seed, "mean",
                settings.n_resamples, settings.confidence,
            )  # fmt: skip
            rows.append(
                {
                    "scenario": name,
                    "symbol": symbol,
                    "n_trades": own.height,
                    "mean_net_bps": interval.estimate,
                    "ci_lower": interval.lower,
                    "ci_upper": interval.upper,
                    **{f"mean_{part}": own[part].mean() for part in PARTS},
                    "hit_rate": float((net > 0).mean()),
                    "mean_holding_min": (own["exit_ts_ms"] - own["ts_ms"]).mean() / 60_000,
                    "mean_filled_share": own["filled_share"].mean(),
                }
            )
    return pl.DataFrame(rows)


def stage2_walk(trades: pl.DataFrame, comparison: pl.DataFrame) -> pl.DataFrame:
    """From the hardened engine to Stage 2, one timing change at a time.

    ``trades`` holds the hardened scenario and the `reconcile.Step` runs, sequenced;
    ``comparison`` is the output of `stage2_comparison`.
    """
    stage2 = dict(zip(comparison["symbol"], comparison["stage2_net_bps"], strict=True))
    rows = []
    for symbol, own in _by_symbol(trades):
        before = None
        for name in ("hardened", *Step):
            step = own.filter(pl.col("scenario") == str(name))
            net = step["net_bps"].mean()
            rows.append(
                {
                    "symbol": symbol,
                    "step": str(name),
                    "n_trades": step.height,
                    "mean_net_bps": net,
                    "mean_gross_bps": step["gross_bps"].mean(),
                    "change_bps": None if before is None else net - before,
                    "distance_to_stage2_bps": net - stage2[symbol],
                }
            )
            before = net
    return pl.DataFrame(rows, infer_schema_length=None)


def stage2_comparison(trades: pl.DataFrame, events: pl.DataFrame, key: str) -> pl.DataFrame:
    """Hardened engine against the Stage 2 version, on the trades both versions took.

    ``trades`` is the hardened scenario after sequencing; ``events`` the Stage 2 trades
    after sequencing, with their ``trade_*_{key}`` columns.
    """
    old = events.select(
        "event_id",
        pl.col(f"trade_net_bps_{key}").alias("old_net"),
        pl.col(f"trade_gross_bps_{key}").alias("old_gross"),
        pl.col(f"trade_impact_bps_{key}").alias("old_impact"),
        pl.col(f"trade_exit_ts_ms_{key}").alias("old_exit"),
        pl.col("symbol").alias("old_symbol"),
    )
    both = trades.join(old, on="event_id", how="inner")
    rows = []
    for symbol, new in _by_symbol(trades):
        before = old if symbol == ALL else old.filter(pl.col("old_symbol") == symbol)
        shared = both if symbol == ALL else both.filter(pl.col("symbol") == symbol)
        stage2, stage3 = float(before["old_net"].mean()), float(new["net_bps"].mean())
        rows.append(
            {
                "symbol": symbol,
                "stage2_trades": before.height,
                "stage3_trades": new.height,
                "stage2_net_bps": stage2,
                "stage3_net_bps": stage3,
                "relative_difference": (stage3 - stage2) / abs(stage2),
                "shared_trades": shared.height,
                "shared_gross_change_bps": (shared["gross_bps"] - shared["old_gross"]).mean(),
                "shared_impact_change_bps": (shared["impact_bps"] - shared["old_impact"]).mean(),
                "shared_net_change_bps": (shared["net_bps"] - shared["old_net"]).mean(),
                "shared_exit_change_s": (shared["exit_ts_ms"] - shared["old_exit"]).median()
                / 1_000,
                "net_correlation": float(
                    np.corrcoef(shared["net_bps"].to_numpy(), shared["old_net"].to_numpy())[0, 1]
                ),
            }
        )
    return pl.DataFrame(rows)
