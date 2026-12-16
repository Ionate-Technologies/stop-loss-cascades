"""Playing trained policies over held-out events (PRD Stage 5).

Every policy plays the same events greedily, one 60-minute episode each, on the hardened
backtester or on a flawed one. One row per episode comes back, with its P&L by source and
what the policy did. The statistics are in `rl.gap`.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.flags import HARDENED, NAIVE, Flaw, FlawSet
from stop_loss_cascades.backtest.universe import Universe
from stop_loss_cascades.config import ProjectConfig, load_config
from stop_loss_cascades.data.parquet import day_start_ms
from stop_loss_cascades.eval.folds import Split
from stop_loss_cascades.rl.env import ACTIONS, CascadeEnv
from stop_loss_cascades.rl.episode_cache import EPISODE_MS, EPISODE_STEPS, EpisodeCache
from stop_loss_cascades.rl.train import (
    MODEL_FILE,
    UNIVERSE_VARIANTS,
    split_cache,
    training_runs,
    variant_flaws,
)

type Policy = Callable[[np.ndarray], np.ndarray]
"""Observations, one row per environment, to one action each."""

_BATCH = 64


def load_policy(model_path: Path) -> Policy:
    """A saved PPO model acting greedily."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(model_path, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]


def one_at_a_time(events: pl.DataFrame) -> np.ndarray:
    """Events to play: those that start after the asset's previous episode has ended."""
    order = events.with_row_index("at").sort("break_ms", "event_id")
    keep = np.zeros(events.height, dtype=bool)
    free: dict[str, int] = {}
    for at, symbol, start in order.select("at", "symbol", "break_ms").iter_rows():
        if start >= free.get(symbol, 0):
            keep[at] = True
            free[symbol] = start + EPISODE_MS
    return keep


def play(policy: Policy, cache: EpisodeCache, flaws: FlawSet) -> pl.DataFrame:
    """Play every event of the cache once.

    Returns:
        One row per event, in cache order: its identity; net, gross, fee, impact and
        funding in bps; turnover and orders; ``action_0`` to ``action_8`` as step counts;
        ``steps_with`` and ``steps_against`` (steps holding a position in or against the
        direction of the break); ``positions`` (times one was opened or turned round); and
        ``stopped`` (positions closed inside a step that asked for a stop and target).
    """
    rows: list[dict[str, float]] = []
    downs = (cache.events["direction"] == "down").to_numpy()
    envs = [CascadeEnv(cache, flaws) for _ in range(min(_BATCH, len(cache)))]
    for start in range(0, len(cache), _BATCH):
        events = range(start, min(start + _BATCH, len(cache)))
        live = envs[: len(events)]
        obs = np.stack(
            [e.reset(options={"event": i})[0] for e, i in zip(live, events, strict=True)]
        )
        n = len(live)
        counts = np.zeros((n, len(ACTIONS)), dtype=np.int64)
        held = np.zeros((EPISODE_STEPS + 1, n))
        stopped = np.zeros(n, dtype=np.int64)
        for step in range(EPISODE_STEPS):
            actions = policy(obs)
            counts[np.arange(n), actions] += 1
            for i, env in enumerate(live):
                obs[i], _, _, _, info = env.step(int(actions[i]))
                if step == EPISODE_STEPS - 1:
                    rows.append(info)
            held[step + 1] = np.sign(obs[:, -4])
            pair = np.array([ACTIONS[a][1] for a in actions])
            stopped += pair & (held[step + 1] == 0) & (held[step] != 0)
        way = np.where(downs[events.start : events.stop], -1.0, 1.0)
        opened = (held[1:] != held[:-1]) & (held[1:] != 0)
        for i, row in enumerate(rows[events.start :]):
            row |= {f"action_{a}": int(c) for a, c in enumerate(counts[i])}
            row["steps_with"] = int((held[:, i] == way[i]).sum())
            row["steps_against"] = int((held[:, i] == -way[i]).sum())
            row["positions"] = int(opened[:, i].sum())
            row["stopped"] = int(stopped[i])
    kept = cache.events.select("event_id", "symbol", "ts_ms", "direction", "level_types")
    return pl.concat([kept, pl.DataFrame(rows).drop("event")], how="horizontal")


def trace(policy: Policy, cache: EpisodeCache, event: int, flaws: FlawSet) -> pl.DataFrame:
    """One episode step by step: time, price, level, action, position and net result."""
    env = CascadeEnv(cache, flaws)
    obs, _ = env.reset(options={"event": event})
    rows = [(0.0, env.price, -1, 0.0, 0.0)]
    for step in range(EPISODE_STEPS):
        action = int(policy(obs[None])[0])
        obs, *_ = env.step(action)
        rows.append(((step + 1) / 4, env.price, action, float(obs[-4]), env.net_bps))
    names = ["minute", "price", "action", "position", "net_bps"]
    return pl.DataFrame(rows, schema=names, orient="row")


@dataclass(frozen=True)
class EvalJob:
    """One policy on one split and backtester."""

    run_id: str
    variant: str
    fold: int
    seed: int
    split: Split
    mode: str
    """``hardened``, ``naive``, or ``flawed`` for the variant's own single flaw."""
    flaws: FlawSet
    cache_dir: Path
    model: Path
    use_universe: bool = False


def run_job(job: EvalJob, config_dir: Path | None = None) -> pl.DataFrame:
    """Play a job's events; its identity is added as columns."""
    config = load_config(config_dir)
    cache = split_cache(EpisodeCache.open(job.cache_dir), config, job.fold, job.split)
    if job.use_universe:
        universe = Universe.from_config(config.assets)
        restricted = CascadeEnv(cache, job.flaws, universe=universe).episodes
        assert restricted is not None
        cache = restricted
    cache = cache.subset(one_at_a_time(cache.events))
    return play(load_policy(job.model), cache, job.flaws).with_columns(
        pl.lit(job.run_id).alias("run_id"),
        pl.lit(job.variant).alias("variant"),
        pl.lit(job.fold).alias("fold"),
        pl.lit(job.seed).alias("seed"),
        pl.lit(job.mode).alias("mode"),
    )


def run_jobs(
    jobs: list[EvalJob], workers: int, config_dir: Path | None = None
) -> list[pl.DataFrame]:
    """Run jobs in parallel; results come back in the order of ``jobs``."""
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(run_job, jobs, [config_dir] * len(jobs)))


def evaluation_jobs(
    config: ProjectConfig, cache_dir: Path, universe_dir: Path, runs_dir: Path
) -> list[EvalJob]:
    """Every (policy, backtester) pair of Stage 5, on the test split of the policy's fold.

    All policies play the hardened backtester. Variant A also plays the naive one, and in
    fold 4 the naive one with each flaw repaired. C1 to C7 also play their own flaw.
    """
    jobs = []
    last = max(f.id for f in config.folds.folds)
    for spec in training_runs(config):
        modes: dict[str, FlawSet] = {"hardened": HARDENED}
        if spec.variant == "A":
            modes["naive"] = NAIVE
            if spec.fold == last:
                modes |= {f"repaired_{flaw.value}": NAIVE - {flaw} for flaw in Flaw}
        elif spec.variant.startswith("C"):
            modes["flawed"] = variant_flaws(config, spec.variant)
        universe = spec.variant in UNIVERSE_VARIANTS
        jobs += [
            EvalJob(
                spec.run_id, spec.variant, spec.fold, spec.seed, Split.TEST, mode, flaws,
                universe_dir if universe else cache_dir,
                runs_dir / spec.run_id / MODEL_FILE, universe,
            )
            for mode, flaws in modes.items()
        ]  # fmt: skip
    return jobs


REPLAY_QUANTILE = 0.9


def replay_event(episodes: pl.DataFrame, variant: str) -> str:
    """The test event that shows a flaw at work for seed 0 of its policy.

    The event at the 90th percentile of the profit that disappears on the hardened
    backtester: clearly affected, but not the most extreme case.
    """
    own = episodes.filter((pl.col("variant") == variant) & (pl.col("seed") == 0))
    both = own.filter(pl.col("mode") == "flawed").join(
        own.filter(pl.col("mode") == "hardened").select("event_id", pl.col("net_bps").alias("h")),
        on="event_id",
    )
    ranked = both.with_columns((pl.col("net_bps") - pl.col("h")).alias("lost"))
    ranked = ranked.sort("lost", "event_id")
    return ranked["event_id"][round(REPLAY_QUANTILE * (ranked.height - 1))]


def replays(
    episodes: pl.DataFrame, config: ProjectConfig, cache_dir: Path, universe_dir: Path, runs: Path
) -> pl.DataFrame:
    """One event per flaw, step by step, with the flaw and without it.

    The survivorship flaw changes which coins exist, not how an episode plays, so its
    replay is the C6 policy's worst event in LUNAUSDT's last days: a coin that policy was
    never shown.
    """
    last, out = max(f.id for f in config.folds.folds), []
    cache, universe = EpisodeCache.open(cache_dir), EpisodeCache.open(universe_dir)
    for number, flaw in enumerate(Flaw, start=1):
        variant = f"C{number}"
        policy = load_policy(runs / f"{variant}-fold{last}-seed0" / MODEL_FILE)
        modes: dict[str, FlawSet] = {"hardened": HARDENED, "flawed": frozenset({flaw})}
        if flaw == Flaw.SURVIVORSHIP:
            final = (pl.col("symbol") == "LUNAUSDT") & (
                pl.col("ts_ms") >= day_start_ms(date(2022, 5, 9))
            )
            source = universe.subset(universe.events.select(final).to_series().to_numpy())
            source = source.subset(one_at_a_time(source.events))
            result = play(policy, source, HARDENED).sort("net_bps")
            event_id, modes = result["event_id"][0], {"hardened": HARDENED}
        else:
            source, event_id = cache, replay_event(episodes, variant)
        at = int(np.flatnonzero((source.events["event_id"] == event_id).to_numpy())[0])
        event = source.events.row(at, named=True)
        for mode, flaws in modes.items():
            out.append(
                trace(policy, source, at, flaws).with_columns(
                    pl.lit(flaw.value).alias("flaw"),
                    pl.lit(mode).alias("mode"),
                    pl.lit(event_id).alias("event_id"),
                    pl.lit(event["level_price"]).alias("level_price"),
                    pl.lit(event["ts_ms"]).alias("ts_ms"),
                    pl.lit(event["symbol"]).alias("symbol"),
                )
            )
    return pl.concat(out)
