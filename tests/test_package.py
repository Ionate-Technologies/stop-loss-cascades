"""Smoke test: the package imports and exposes a version."""

import stop_loss_cascades


def test_package_has_version() -> None:
    assert stop_loss_cascades.__version__ == "0.1.0"
