"""Gymnasium environment wrapping the backtester (PRD Stage 4).

`CascadeEnv` plays one break event per episode: 60 minutes in 15-second steps (240 steps).
The backtester mode (naive, hardened or a single flaw) is a constructor argument so every
training variant shares the same environment code. Spaces are declared here; dynamics are
implemented in Stage 4. Orders in this module are simulated orders only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from stop_loss_cascades.backtest.flags import HARDENED, FlawSet

if TYPE_CHECKING:
    from stop_loss_cascades.rl.episode_cache import EpisodeCache

TARGET_POSITIONS: tuple[float, ...] = (0.0, -0.5, -1.0, 0.5, 1.0)
"""Flat, short 50%, short 100%, long 50%, long 100% of the reference notional."""

OBS_FIELDS: tuple[str, ...] = (
    "level_prev_day",
    "level_prev_week",
    "level_week_52",
    "level_swing_4h",
    "level_round_number",
    "break_direction",
    "distance_from_level",
    "merged_level_count",
    "ret_15s",
    "ret_1m",
    "ret_5m",
    "ret_15m",
    "ret_60m",
    "flow_z_peak_10s",
    "flow_z_peak_60s",
    "liquidation_proxy",
    "oi_change",
    "funding_rate",
    "sigma",
    "tod_sin",
    "tod_cos",
    "position",
    "unrealised_pnl",
    "time_since_break",
    "time_in_position",
)
OBS_DIM = len(OBS_FIELDS)

EPISODE_MINUTES = 60
STEP_SECONDS = 15
EPISODE_STEPS = 240
DRAWDOWN_PENALTY = 0.5


class CascadeEnv(gym.Env[np.ndarray, int]):
    """One episode per break event, 60 minutes in 15-second steps.

    Reward: the per-step change in account equity after costs, in basis points of
    reference capital, minus 0.5 x any increase in drawdown from the episode's equity peak.
    Any open position is closed at the end of the episode with costs charged.

    Observation: the level-type fields are multi-hot (a merged event sets every level type
    involved). The plan says "about 30" observations; its enumerated list gives these 25.
    Actions: discrete target position, see `TARGET_POSITIONS`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        episodes: EpisodeCache | None = None,
        flaws: FlawSet = HARDENED,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.episodes = episodes
        self.flaws = flaws
        self.seed = seed
        self.action_space = spaces.Discrete(len(TARGET_POSITIONS))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode at a sampled break event.

        Rule: sample one event uniformly across assets and level types from the cache and
        return the observation at the break.
        """
        raise NotImplementedError("TODO(Stage 4): sample an event and return the first observation")

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one 15-second step.

        Rule: move to `TARGET_POSITIONS[action]` of reference notional through the
        backtester, charge costs, and return the reward defined in the class docstring;
        at step 240 close any open position with costs charged and truncate.
        """
        raise NotImplementedError("TODO(Stage 4): step dynamics, costs and reward")
