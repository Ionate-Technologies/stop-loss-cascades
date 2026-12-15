"""Shared pytest fixtures."""

from pathlib import Path

import polars as pl
import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that reaches the network through the downloader."""
    from stop_loss_cascades.data import download

    def refuse(request, timeout=None):
        raise AssertionError(f"test tried to reach the network: {request.full_url}")

    monkeypatch.setattr(download, "urlopen", refuse)
    monkeypatch.setattr(download, "RETRY_WAIT_SECONDS", 0.0)


@pytest.fixture
def fixtures_dir() -> Path:
    """Directory holding the synthetic test data."""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def synthetic_tape(fixtures_dir: Path) -> pl.DataFrame:
    """The synthetic TESTUSDT aggTrades cascade tape."""
    return pl.read_csv(fixtures_dir / "synthetic_trades.csv")
