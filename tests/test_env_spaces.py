"""Space declarations of CascadeEnv (PRD Stage 4)."""

import numpy as np
from gymnasium import spaces

from stop_loss_cascades.config import load_ppo
from stop_loss_cascades.rl import env as env_module
from stop_loss_cascades.rl.env import ACTIONS, OBS_DIM, TARGET_POSITIONS, CascadeEnv
from stop_loss_cascades.rl.episode_cache import EPISODE_STEPS, STEP_SECONDS


def test_nine_actions_the_positions_with_and_without_a_stop_and_target() -> None:
    assert CascadeEnv().action_space == spaces.Discrete(9)
    assert [target for target, bracket in ACTIONS if not bracket] == list(TARGET_POSITIONS)
    assert [target for target, bracket in ACTIONS if bracket] == [-0.5, -1.0, 0.5, 1.0]


def test_observation_space_shape_and_dtype() -> None:
    env = CascadeEnv()
    assert env.observation_space.shape == (25,) == (OBS_DIM,)
    assert env.observation_space.dtype == np.float32


def test_constants_match_the_config() -> None:
    config = load_ppo().env
    assert config.target_positions == TARGET_POSITIONS
    assert config.stop_target_sigma == env_module.STOP_TARGET_SIGMA
    assert config.reward.drawdown_penalty == env_module.DRAWDOWN_PENALTY
    assert (config.episode_steps, config.step_seconds) == (EPISODE_STEPS, STEP_SECONDS)
    assert config.observation_dim == OBS_DIM
