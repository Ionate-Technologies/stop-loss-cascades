"""Robustness splits (PRD Stage 6): the main results by regime, asset, level and direction.

Descriptive: intervals are not corrected for the number of rows, and no split decides
anything. A merged event counts in each of its level types.
"""

from __future__ import annotations

from collections.abc import Iterator

import polars as pl

from stop_loss_cascades.backtest.study import one_position_at_a_time
from stop_loss_cascades.eval.bootstrap import day_block_bootstrap
from stop_loss_cascades.eval.metrics import seed_interval
from stop_loss_cascades.events.study import ALL, StudySettings, compare, day_of
from stop_loss_cascades.rl.gap import HARDENED_MODE, NAIVE_MODE

TRAITS = ("direction", "level_types", "regime")


def groups(table: pl.DataFrame) -> Iterator[tuple[str, str, pl.Expr]]:
    """Each split and group present in ``table``, with the filter that selects it."""
    yield ALL, ALL, pl.lit(True)
    for split, column in (("regime", "regime"), ("asset", "symbol"), ("direction", "direction")):
        for group in sorted(table[column].drop_nulls().unique()):
            yield split, group, pl.col(column) == group
    for group in sorted(table["level_types"].explode().drop_nulls().unique()):
        yield "level type", group, pl.col("level_types").list.contains(group)


def effect_table(
    events: pl.DataFrame, controls: pl.DataFrame, horizon: int, settings: StudySettings
) -> pl.DataFrame:
    """Median continuation of events minus their controls, in bps, per group."""
    joined = controls.join(events.select("event_id", *TRAITS), on="event_id")
    matched = events.filter(pl.col("event_id").is_in(joined["event_id"].unique().implode()))
    rows = []
    for split, group, keep in groups(matched):
        found = compare(
            matched.filter(keep), joined.filter(keep), f"c_entry_bps_{horizon}", settings, None
        )
        rows.append({"split": split, "group": group, **found})
    return pl.DataFrame(rows)


def rule_table(events: pl.DataFrame, trades: pl.DataFrame, settings: StudySettings) -> pl.DataFrame:
    """Mean net result of the fixed rule on the hardened engine, per group."""
    taken = one_position_at_a_time(trades.filter(pl.col("scenario") == "hardened"))
    taken = taken.drop("direction").join(events.select("event_id", *TRAITS), on="event_id")
    rows = []
    for split, group, keep in groups(taken):
        own = taken.filter(keep)
        found = day_block_bootstrap(
            own["net_bps"].to_numpy(), day_of(own["ts_ms"]), settings.seed, "mean",
            settings.n_resamples, settings.confidence,
        )  # fmt: skip
        rows.append(
            {
                "split": split,
                "group": group,
                "n_trades": own.height,
                "mean_net_bps": found.estimate,
                "ci_lower": found.lower,
                "ci_upper": found.upper,
                "mean_gross_bps": own["gross_bps"].mean(),
            }
        )
    return pl.DataFrame(rows)


def gap_table(episodes: pl.DataFrame) -> pl.DataFrame:
    """Variant A on the naive and the hardened backtester, variant B hardened, per group.

    ``episodes`` needs a ``regime`` column. The interval is over seeds.
    """
    rows = []
    for split, group, keep in groups(episodes):
        own = episodes.filter(keep)
        naive, hard, trained_hard = (
            own.filter((pl.col("variant") == variant) & (pl.col("mode") == mode))
            .group_by("seed")
            .agg(pl.col("net_bps").mean(), pl.len())
            .sort("seed")
            for variant, mode in (
                ("A", NAIVE_MODE), ("A", HARDENED_MODE), ("B", HARDENED_MODE),
            )
        )  # fmt: skip
        gap, low, high = seed_interval((naive["net_bps"] - hard["net_bps"]).to_numpy())
        rows.append(
            {
                "split": split,
                "group": group,
                "episodes": int(naive["len"][0]),
                "naive_bps": naive["net_bps"].mean(),
                "hardened_bps": hard["net_bps"].mean(),
                "gap_bps": gap,
                "ci_lower": low,
                "ci_upper": high,
                "b_hardened_bps": trained_hard["net_bps"].mean(),
            }
        )
    return pl.DataFrame(rows)
