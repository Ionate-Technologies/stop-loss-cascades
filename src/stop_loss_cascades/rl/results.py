"""Loading the Stage 5 episodes and comparing the policies with the baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.backtest import build as rule_build
from stop_loss_cascades.backtest.costs import CostParams
from stop_loss_cascades.config import ProjectConfig
from stop_loss_cascades.data import pipeline
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.data.pipeline import Store
from stop_loss_cascades.eval.bootstrap import day_block_bootstrap
from stop_loss_cascades.eval.metrics import (
    max_drawdown,
    seed_interval,
    sharpe_ratio,
    sortino_ratio,
)
from stop_loss_cascades.events.build import load_dataset, processed_file
from stop_loss_cascades.events.study import ALL
from stop_loss_cascades.rl import gap
from stop_loss_cascades.rl.episode_cache import EpisodeCache

RANDOM_TRADES = 2_000


def _read(store: Store, *parts: str) -> pl.DataFrame:
    local = store.fetch(processed_file(store, "um", *parts))
    if local is None:
        raise ValueError(f"{'/'.join(parts)} not found; run the step that builds it first")
    return pl.read_parquet(local)


def load_results(store: Store) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The episode table, the replays and the learning curves of `slc evaluate`."""
    names = ("episodes", "replays", "curves")
    episodes, steps, curves = (_read(store, "policy_results", f"{n}.parquet") for n in names)
    return episodes, steps, curves


def _daily_metrics(daily: np.ndarray) -> dict[str, float]:
    return {
        "net_per_day_bps": float(daily.mean()),
        "sharpe": sharpe_ratio(daily),
        "sortino": sortino_ratio(daily),
        "max_drawdown_bps": max_drawdown(daily),
    }


def baseline_table(
    store: Store, episodes: pl.DataFrame, cache_dir: Path, config: ProjectConfig, draws: int
) -> pl.DataFrame:
    """Policies A and B beside the plan's baselines, hardened, on the same test events."""
    symbols = [s.symbol for s in config.assets.symbols]
    hard = episodes.filter(pl.col("mode") == gap.HARDENED_MODE)
    costs, bootstrap = CostParams.from_config(config.costs), config.folds.statistics.bootstrap
    rows: list[dict[str, object]] = []
    for variant, name in (("A", "Policy A (naive-trained)"), ("B", "Policy B (hardened-trained)")):
        own = hard.filter(pl.col("variant") == variant)
        seeds = [s for _, s in own.group_by("seed", maintain_order=True)]
        mean, low, high = seed_interval(np.array([s["net_bps"].mean() for s in seeds]))
        each = [_daily_metrics(gap.daily_results(s, config)[ALL]) for s in seeds]
        rows.append(
            {"strategy": name, "net_bps": mean, "ci_lower": low, "ci_upper": high}
            | {k: float(np.mean([e[k] for e in each])) for k in each[0]}
        )
    played = hard.filter((pl.col("variant") == "A") & (pl.col("seed") == 0)).select(
        "event_id", "symbol", "ts_ms", "fold"
    )
    rules = gap.rule_baselines(
        played,
        load_dataset(store, Market.USD_M, rule_build.DATASET, symbols),
        _read(store, "classifier_predictions", "predictions.parquet"),
    )
    for (name,), own in rules.group_by("baseline", maintain_order=True):
        days = own["ts_ms"].to_numpy() // 86_400_000
        ci = day_block_bootstrap(
            own["net_bps"].to_numpy(), days, 0, "mean", bootstrap.resamples,
            bootstrap.confidence_level,
        )  # fmt: skip
        label = f"{str(name).capitalize()} ({own['traded'].mean():.0%} of events)"
        rows.append(
            {"strategy": label, "net_bps": ci.estimate, "ci_lower": ci.lower, "ci_upper": ci.upper}
            | _daily_metrics(gap.daily_results(own, config)[ALL])
        )
    cache = EpisodeCache.open(cache_dir)
    cache = cache.subset(cache.events["event_id"].is_in(played["event_id"].implode()).to_numpy())
    for variant in ("A", "B"):
        own = hard.filter(pl.col("variant") == variant)
        means = gap.random_entry(own, cache, draws, RANDOM_TRADES, 0, costs)
        low, high = np.quantile(means, [0.025, 0.975])
        rows.append(
            {"strategy": f"Random entry, shaped like {variant}", "net_bps": float(means.mean()),
             "ci_lower": float(low), "ci_upper": float(high)}
        )  # fmt: skip
    held = []
    for symbol in symbols:
        klines = pipeline.load_month_parts(store, Market.USD_M, "klines", symbol)
        paid = pipeline.load_funding(store, symbol)
        assert paid is not None
        paid = paid.select(
            pl.col("funding_time_ms").alias("ts_ms"), pl.col("funding_rate").alias("rate")
        )
        result = gap.buy_and_hold(
            klines, paid, config, costs.taker_fee_bps, played["fold"].unique().to_list()
        )
        held.append({"strategy": f"Buy and hold {symbol}"} | result)
    table = pl.DataFrame(rows, infer_schema_length=None)
    return pl.concat([table, pl.DataFrame(held).drop("total_bps")], how="diagonal_relaxed")


def log_metrics(episodes: pl.DataFrame, path: Path) -> None:
    """Write one line per run and mode, to go with the run registry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes.group_by("run_id", "variant", "fold", "seed", "mode").agg(
        pl.len().alias("episodes"), pl.col("net_bps", "gross_bps", "orders").mean()
    ).sort("run_id", "mode").write_csv(path, float_precision=4)
