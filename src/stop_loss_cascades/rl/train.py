"""PPO training runs (PRD Stage 5).

A run trains Stable-Baselines3 PPO on `CascadeEnv` for one variant, fold and seed and
writes its model, its learning curve and a record of what was run. Many runs go in
parallel, one process and one core each, sharing the episode cache through the page
cache. The parent process alone writes the registry. Heavy imports stay inside functions.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.flags import HARDENED, FlawSet
from stop_loss_cascades.backtest.universe import Universe
from stop_loss_cascades.config import HOLDOUT_FOLD, PPOConfig, ProjectConfig, load_config
from stop_loss_cascades.eval import registry
from stop_loss_cascades.eval.folds import Split, in_split
from stop_loss_cascades.rl.env import CascadeEnv
from stop_loss_cascades.rl.episode_cache import EpisodeCache

MODEL_FILE, CURVE_FILE, RECORD_FILE = "model.zip", "curve.csv", "record.json"
UNIVERSE_VARIANTS = ("C6", "B20")
"""Variants that play the 20-coin universe instead of the main four assets."""
CONTROL = "B20"
CONTROL_RUNS = 3
_SEED_STRIDE = 100
"""Environments of one run are seeded seed x 100, +1, +2 ... so runs never share draws."""


@dataclass(frozen=True)
class Hyperparameters:
    """The PPO settings a tuning run may change."""

    learning_rate: float
    n_steps: int
    batch_size: int
    ent_coef: float
    gamma: float
    reward_scale: float

    @classmethod
    def from_config(cls, ppo: PPOConfig) -> Hyperparameters:
        return cls(**{name: getattr(ppo, name) for name in cls.__dataclass_fields__})


@dataclass(frozen=True)
class RunSpec:
    """One training run."""

    variant: str
    fold: int
    seed: int
    split: Split
    params: Hyperparameters
    total_steps: int
    name: str = ""
    """Set for tuning runs; other runs are named after variant, fold and seed."""

    @property
    def run_id(self) -> str:
        return self.name or f"{self.variant}-fold{self.fold}-seed{self.seed}"


def variant_flaws(config: ProjectConfig, variant: str) -> FlawSet:
    if variant == CONTROL:
        return HARDENED
    return frozenset(config.variants[variant].train_flaws)


def variant_universe(config: ProjectConfig, variant: str) -> Universe | None:
    return Universe.from_config(config.assets) if variant in UNIVERSE_VARIANTS else None


def training_runs(config: ProjectConfig) -> list[RunSpec]:
    """Every run of the plan's table, and the control runs for C6."""
    params = Hyperparameters.from_config(config.ppo)
    steps = config.ppo.total_timesteps
    runs = [
        RunSpec(v.key, fold, seed, Split.TRAIN, params, steps)
        for v in config.variants.values()
        for fold in v.folds
        for seed in range(v.seeds)
    ]
    fold = config.variants["C6"].folds[0]
    return runs + [
        RunSpec(CONTROL, fold, seed, Split.TRAIN, params, steps) for seed in range(CONTROL_RUNS)
    ]


def final_runs(config: ProjectConfig) -> list[RunSpec]:
    """Stage 6: variants A and B trained on the whole development period, for the holdout."""
    params = Hyperparameters.from_config(config.ppo)
    return [
        RunSpec(
            key, HOLDOUT_FOLD, seed, Split.TRAIN, params, config.ppo.total_timesteps,
            f"{key}-final-seed{seed}",
        )
        for key in ("A", "B")
        for seed in range(config.variants[key].seeds)
    ]  # fmt: skip


def tuning_runs(config: ProjectConfig) -> list[RunSpec]:
    """The plan's configuration first, then distinct random draws from the grid."""
    tuning, ppo = config.ppo.tuning, config.ppo
    rng = np.random.default_rng(tuning.seed)
    first = Hyperparameters.from_config(ppo)
    chosen = [first]
    grid = {name: getattr(tuning.grid, name) for name in Hyperparameters.__dataclass_fields__}
    while len(chosen) < tuning.budget_configurations:
        draw = Hyperparameters(**{k: v[rng.integers(len(v))] for k, v in grid.items()})
        if draw not in chosen:
            chosen.append(draw)
    base = RunSpec("B", tuning.fold, tuning.seed, Split.TUNE_TRAIN, first, ppo.total_timesteps)
    return [replace(base, params=p, name=f"tune-{i:02d}") for i, p in enumerate(chosen)]


def split_cache(
    cache: EpisodeCache, config: ProjectConfig, fold: int, split: Split
) -> EpisodeCache:
    """The events of one split of one fold."""
    days = config.folds
    keep = in_split(cache.events["ts_ms"].to_numpy(), days.fold(fold), split, days.embargo_days)
    return cache.subset(keep)


def _curve_callback(every: int):
    """Mean episode result and action use over each ``every`` steps."""
    from stable_baselines3.common.callbacks import BaseCallback

    class Curve(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.rows: list[dict[str, float]] = []
            self.episodes: list[dict[str, Any]] = []
            self.actions = np.zeros(9, dtype=np.int64)
            self.next = every

        def _on_step(self) -> bool:
            self.actions += np.bincount(self.locals["actions"], minlength=9)
            self.episodes += [i for i in self.locals["infos"] if "net_bps" in i]
            if self.num_timesteps >= self.next and self.episodes:
                self.flush()
                self.next += every
            return True

        def _on_training_end(self) -> None:
            if self.episodes:
                self.flush()

        def flush(self) -> None:
            row: dict[str, float] = {"steps": self.num_timesteps, "episodes": len(self.episodes)}
            for name in ("net_bps", "gross_bps", "fee_bps", "impact_bps", "orders"):
                row[name] = float(np.mean([e[name] for e in self.episodes]))
            share = self.actions / self.actions.sum()
            row |= {f"action_{i}": float(s) for i, s in enumerate(share)}
            self.rows.append(row)
            self.episodes, self.actions = [], np.zeros(9, dtype=np.int64)

    return Curve()


def train_run(spec: RunSpec, cache_dir: Path, out_dir: Path, config_dir: Path | None = None) -> str:
    """Train one run and write ``<out_dir>/<run_id>/``; a finished run is left alone."""
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from stop_loss_cascades.data.parquet import current_commit

    folder = out_dir / spec.run_id
    if (folder / RECORD_FILE).exists():
        return spec.run_id
    torch.set_num_threads(1)
    config, started = load_config(config_dir), time.time()
    ppo, params = config.ppo, spec.params
    cache = split_cache(EpisodeCache.open(cache_dir), config, spec.fold, spec.split)
    flaws, universe = variant_flaws(config, spec.variant), variant_universe(config, spec.variant)
    shared = CascadeEnv(cache, flaws, universe=universe).episodes
    assert shared is not None

    def make() -> gym.Env:
        env = CascadeEnv(shared, flaws)
        return gym.wrappers.TransformReward(env, lambda r: r * params.reward_scale)

    curve = _curve_callback(max(spec.total_steps // 50, 1))
    model = PPO(
        ppo.policy,
        DummyVecEnv([make] * ppo.n_envs),
        learning_rate=params.learning_rate,
        n_steps=params.n_steps // ppo.n_envs,
        batch_size=params.batch_size,
        gamma=params.gamma,
        gae_lambda=ppo.gae_lambda,
        ent_coef=params.ent_coef,
        policy_kwargs={"net_arch": list(ppo.net_arch)},
        seed=spec.seed * _SEED_STRIDE,
        device=ppo.device,
    )
    model.learn(spec.total_steps, callback=curve)
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / MODEL_FILE)
    pl.DataFrame(curve.rows).write_csv(folder / CURVE_FILE, float_precision=5)
    record = {
        **asdict(spec),
        "run_id": spec.run_id,
        "events": len(shared),
        "steps": model.num_timesteps,
        "git_commit": current_commit(),
        "started_utc_ms": int(started * 1000),
        "seconds": round(time.time() - started),
        "last_net_bps": curve.rows[-1]["net_bps"],
    }
    (folder / RECORD_FILE).write_text(json.dumps(record, indent=1), encoding="utf-8")
    return spec.run_id


def run_all(
    specs: list[RunSpec],
    cache_dir: Path,
    out_dir: Path,
    workers: int,
    config_dir: Path | None = None,
) -> Iterator[str]:
    """Train runs in parallel, yielding each id as it finishes. A failed run raises at the end."""
    failed: list[str] = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(train_run, s, cache_dir, out_dir, config_dir): s for s in specs}
        for job in as_completed(jobs):
            error = job.exception()
            if error is None:
                yield job.result()
            else:
                failed.append(f"{jobs[job].run_id}: {error!r}")
    if failed:
        raise RuntimeError("runs failed: " + "; ".join(failed))


def register(stage: str, spec: RunSpec, out_dir: Path, metrics: dict[str, Any], path: Path) -> None:
    """Log a finished run once; a run already logged is left as it is."""
    record = json.loads((out_dir / spec.run_id / RECORD_FILE).read_text(encoding="utf-8"))
    if spec.run_id in registry.read_registry(path)["run_id"]:
        return
    registry.append_run(
        registry.RunRecord(
            spec.run_id,
            stage,
            spec.variant,
            json.dumps({**asdict(spec.params), "total_steps": spec.total_steps}),
            spec.seed,
            spec.fold,
            record["git_commit"],
            record["started_utc_ms"],
            json.dumps({**metrics, "train_seconds": record["seconds"]}),
        ),
        path,
    )


def choose(specs: list[RunSpec], scores: list[float], tie_bps: float) -> RunSpec:
    """The best-scoring configuration; the plan's (the first) unless clearly beaten."""
    best = int(np.argmax(scores))
    return specs[best] if scores[best] > scores[0] + tie_bps else specs[0]


def with_steps(specs: list[RunSpec], total_steps: int | None) -> list[RunSpec]:
    """The same runs shortened, for timing and tests."""
    return specs if total_steps is None else [replace(s, total_steps=total_steps) for s in specs]
