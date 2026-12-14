"""Shared pytest fixtures."""

from pathlib import Path

import polars as pl
import pytest


@pytest.fixture
def fixtures_dir() -> Path:
    """Directory holding the synthetic test data."""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def synthetic_tape(fixtures_dir: Path) -> pl.DataFrame:
    """The synthetic TESTUSDT aggTrades cascade tape."""
    return pl.read_csv(fixtures_dir / "synthetic_trades.csv")
