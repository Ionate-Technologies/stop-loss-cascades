"""Report writing (PRD Stages 2-6).

Writes result tables and plots into ``reports/<stage>/`` (``stage2``, ``stage4``,
``stage5``, ``holdout``) so they can be committed. Tables are CSV, plots PNG.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from matplotlib.figure import Figure

REPORTS_ROOT = Path("reports")


def report_dir(stage: str, root: Path = REPORTS_ROOT) -> Path:
    """Return (creating if needed) ``reports/<stage>/``."""
    path = root / stage
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_table(table: pl.DataFrame, stage: str, name: str, root: Path = REPORTS_ROOT) -> Path:
    """Write a result table as ``reports/<stage>/<name>.csv`` and return its path."""
    path = report_dir(stage, root) / f"{name}.csv"
    table.write_csv(path, float_precision=6)
    return path


def write_figure(figure: Figure, stage: str, name: str, root: Path = REPORTS_ROOT) -> Path:
    """Save a plot as ``reports/<stage>/<name>.png`` and return its path."""
    path = report_dir(stage, root) / f"{name}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    return path
