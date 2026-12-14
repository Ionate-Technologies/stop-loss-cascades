"""Runnable entry point for the stage runner.

Usage: uv run python scripts/slc.py --help

The same app is installed as the ``slc`` console script.
"""

from stop_loss_cascades.cli import app

if __name__ == "__main__":
    app()
