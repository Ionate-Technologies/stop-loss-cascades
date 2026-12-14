"""PPO training entry points (PRD Stage 5).

Trains Stable-Baselines3 PPO (MlpPolicy, two hidden layers of 256) on `CascadeEnv`:
learning rate 3e-4, n_steps 2,048, batch size 256, gamma 0.99, GAE lambda 0.95, entropy
coefficient 0.01, 5 million environment steps per run. Tuning uses 20 configurations on the
fold 1 validation period only, then the configuration is frozen. Heavy imports stay inside
functions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def train_variant(
    variant: str,
    fold: int,
    seed: int,
    total_timesteps: int = 5_000_000,
    output_dir: Path | None = None,
) -> Path:
    """Train one PPO run and return the path of the saved model.

    Rule: variants are A (naive), B (hardened) and C1-C7 (hardened plus one flaw, fold 4
    only); the PPO hyperparameters are frozen after tuning; the run is logged to
    runs/registry.parquet with config, seed, fold and git commit.
    """
    raise NotImplementedError("TODO(Stage 5): train one PPO variant, fold and seed")


def tune_ppo(
    budget: int = 20,
    fold: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Search PPO configurations and return the best one.

    Rule: variant B only, at most 20 configurations, scored on the validation period of
    fold 1 (Jul-Dec 2023); the result is then frozen for every other fold and variant.
    """
    raise NotImplementedError("TODO(Stage 5): PPO tuning within the 20-configuration budget")
