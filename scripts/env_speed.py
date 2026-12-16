"""Steps per second of CascadeEnv on one core (Stage 4 acceptance: at least 3,000).

Plays random actions on drawn episodes of a cache, resets included, after a warm-up.

    uv run python scripts/env_speed.py data/episode_cache --steps 200000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from stop_loss_cascades.backtest.flags import HARDENED, NAIVE
from stop_loss_cascades.rl.env import CascadeEnv
from stop_loss_cascades.rl.episode_cache import EpisodeCache


def steps_per_second(env: CascadeEnv, steps: int, seed: int) -> float:
    actions = np.random.default_rng(seed).integers(0, env.action_space.n, steps).tolist()
    env.reset(seed=seed)
    began = time.perf_counter()
    for action in actions:
        if env.step(action)[2]:
            env.reset()
    return steps / (time.perf_counter() - began)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cache = EpisodeCache.open(args.cache)
    for name, flaws in (("hardened", HARDENED), ("naive", NAIVE)):
        for run in ("first pass", "second pass"):
            rate = steps_per_second(CascadeEnv(cache, flaws), args.steps, args.seed)
            print(f"{name}, {run}: {rate:,.0f} steps a second")


if __name__ == "__main__":
    main()
