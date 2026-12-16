"""Run registry (PRD Stage 5).

Every configuration run is appended to ``runs/registry.parquet`` with its config,
seed, fold and git commit. Stage 6 reads it to count trials for the Deflated Sharpe Ratio.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl

REGISTRY_PATH = Path("runs/registry.parquet")

SCHEMA: dict[str, type[pl.DataType]] = {
    "run_id": pl.String,
    "stage": pl.String,
    "variant": pl.String,
    "config_json": pl.String,
    "seed": pl.Int64,
    "fold": pl.Int64,
    "git_commit": pl.String,
    "started_utc_ms": pl.Int64,
    "metrics_json": pl.String,
}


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


def read_registry(path: Path = REGISTRY_PATH) -> pl.DataFrame:
    """Read the registry (empty frame with the schema if absent)."""
    return pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=SCHEMA)


def append_run(record: RunRecord, path: Path = REGISTRY_PATH) -> None:
    """Append one run, creating the registry if needed. Only one process may write.

    A run is never replaced: logging the same ``run_id`` again is an error, so the count
    of configurations tried cannot shrink.
    """
    known = read_registry(path)
    if record.run_id in known["run_id"]:
        raise ValueError(f"run {record.run_id} is already in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pl.concat([known, pl.DataFrame([asdict(record)], schema=SCHEMA)])
    scratch = path.with_suffix(".tmp")
    table.write_parquet(scratch)
    scratch.replace(path)
