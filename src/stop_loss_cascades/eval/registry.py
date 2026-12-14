"""Run registry (PRD Stage 5).

Every configuration run is appended to ``runs/registry.parquet`` with its config,
seed, fold and git commit. Stage 5 expects all 61 runs logged; Stage 6 reads the
registry to count trials for the Deflated Sharpe Ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

REGISTRY_PATH = Path("runs/registry.parquet")


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One logged run."""

    run_id: str
    stage: str
    variant: str
    config_json: str
    seed: int
    fold: int
    git_commit: str
    started_utc_ms: int
    metrics_json: str


def append_run(record: RunRecord, path: Path = REGISTRY_PATH) -> None:
    """Append one run to the registry, creating it if needed."""
    raise NotImplementedError("TODO(Stage 5): append a run to runs/registry.parquet")


def read_registry(path: Path = REGISTRY_PATH) -> pl.DataFrame:
    """Read the registry (empty frame with the schema if absent)."""
    raise NotImplementedError("TODO(Stage 5): read runs/registry.parquet")
