"""Playing trained policies over held-out events (PRD Stage 5).

Every policy plays the same events greedily, one 60-minute episode each, on the hardened
backtester or on a flawed one. One row per episode comes back, with its P&L by source and
what the policy did. The statistics are in `rl.gap`.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.flags import FlawSet
from stop_loss_cascades.backtest.universe import Universe
from stop_loss_cascades.config import load_config
from stop_loss_cascades.eval.folds import Split
from stop_loss_cascades.rl.env import ACTIONS, CascadeEnv
from stop_loss_cascades.rl.episode_cache import EPISODE_MS, EPISODE_STEPS, EpisodeCache
from stop_loss_cascades.rl.train import split_cache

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
