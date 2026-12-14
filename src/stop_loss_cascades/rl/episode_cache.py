"""Per-event episode cache for the RL environment (PRD Stage 4).

Precomputes, for every break event, the arrays the environment needs (prices, features and
flow at each 15-second step over the 60-minute episode) so that `CascadeEnv` steps at
3,000 steps a second or more on one core. Built from the event table and 1-second table.
"""

from __future__ import annotations

from pathlib import Path


class EpisodeCache:
    """Per-event arrays, indexed by event, for fast environment stepping."""

    def __init__(self, n_events: int, symbols: tuple[str, ...] = ()) -> None:
        self.n_events = n_events
        self.symbols = symbols

    def sample_event(self, rng_seed: int) -> int:
        """Return an event index sampled uniformly across assets and level types."""
        raise NotImplementedError("TODO(Stage 4): uniform event sampling over asset and level type")


def build_episode_cache(
    events_path: Path,
    seconds_path: Path,
    fold: int,
    split: str = "train",
) -> EpisodeCache:
    """Build the cache for one walk-forward fold and split.

    Rule: one episode per break event, 240 steps of 15 seconds; every observation field is
    computed only from data up to the step time, normalised by sigma or a z-score.
    """
    raise NotImplementedError("TODO(Stage 4): precompute per-event episode arrays")
