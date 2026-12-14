"""Space declarations of CascadeEnv (PRD Stage 4)."""

import numpy as np
import pytest
from gymnasium import spaces

from stop_loss_cascades.rl.env import (
    EPISODE_STEPS,
    OBS_DIM,
    TARGET_POSITIONS,
    CascadeEnv,
)


def test_env_constructs_with_discrete_action_space() -> None:
    env = CascadeEnv()
    assert env.action_space == spaces.Discrete(5)


def test_observation_space_shape_and_dtype() -> None:
    env = CascadeEnv()
    assert env.observation_space.shape == (25,)
    assert env.observation_space.dtype == np.float32
    assert OBS_DIM == 25


def test_constants() -> None:
    assert len(TARGET_POSITIONS) == 5
    assert EPISODE_STEPS == 240


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Stage 4: env dynamics")
def test_env_passes_check_env() -> None:
    """CascadeEnv passes gymnasium.utils.env_checker.check_env (Stage 4 acceptance criterion)."""
    from gymnasium.utils.env_checker import check_env

    env = CascadeEnv()
    env.reset(seed=0)
    check_env(env)
