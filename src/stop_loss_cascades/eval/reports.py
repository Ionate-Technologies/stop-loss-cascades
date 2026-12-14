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
    raise NotImplementedError("TODO(Stage 2): resolve and create reports/<stage>/")


def write_table(table: pl.DataFrame, stage: str, name: str, root: Path = REPORTS_ROOT) -> Path:
    """Write a result table as ``reports/<stage>/<name>.csv`` and return its path."""
    raise NotImplementedError("TODO(Stage 2): write a results table")


def write_figure(figure: Figure, stage: str, name: str, root: Path = REPORTS_ROOT) -> Path:
    """Save a plot as ``reports/<stage>/<name>.png`` and return its path."""
    raise NotImplementedError("TODO(Stage 2): write a results plot")
