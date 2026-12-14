"""Stage runner for Stop-Loss Cascades (PRD Stages 0-7).

Each command is a stub for one pipeline stage. Heavy libraries are imported inside the
commands that need them, so ``slc --help`` stays fast.
"""

import subprocess
from datetime import datetime
from pathlib import Path

import typer

app = typer.Typer(
    no_args_is_help=True,
    help="Stop-Loss Cascades stage runner (PRD Stages 0-7). Historical research only.",
)

DEFAULT_CONFIG_DIR = Path("configs")

SymbolOpt = typer.Option(None, "--symbol", help="Perpetual symbol, e.g. BTCUSDT. Default: all.")
StartOpt = typer.Option(None, "--start", help="First UTC date, YYYY-MM-DD.")
EndOpt = typer.Option(None, "--end", help="Last UTC date, YYYY-MM-DD.")
ConfigDirOpt = typer.Option(DEFAULT_CONFIG_DIR, "--config-dir", help="Directory of YAML configs.")
FoldOpt = typer.Option(None, "--fold", min=1, max=4, help="Walk-forward fold (1-4).")
SeedOpt = typer.Option(0, "--seed", help="Random seed.")


def git_tree_is_clean(repo_root: Path | None = None) -> bool:
    """Return True only if ``git status --porcelain`` succeeds and prints nothing.

    Any output, a non-zero exit or a failure to run git counts as not clean.
    """
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return result.returncode == 0 and not result.stdout.strip()


@app.command()
def download(
    dataset: str = typer.Option(
        "aggTrades",
        "--dataset",
        help="aggTrades, klines, metrics, fundingRate or liquidationSnapshot.",
    ),
    symbol: str | None = SymbolOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 0-1: download Binance public data with checksum verification."""
    raise NotImplementedError("TODO(Stage 0-1): download and verify Binance public data")


@app.command("build-levels")
def build_levels(
    symbol: str | None = SymbolOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 1: build the level table, each level with an available_from timestamp."""
    raise NotImplementedError("TODO(Stage 1): build the level table")


@app.command("detect-events")
def detect_events(
    symbol: str | None = SymbolOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 2: detect break events and draw matched control moments."""
    raise NotImplementedError("TODO(Stage 2): detect break events and draw controls")


@app.command("validate-proxy")
def validate_proxy(
    symbol: str | None = SymbolOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 2: validate the liquidation proxy against snapshots (Jan 2022 - Mar 2024)."""
    raise NotImplementedError("TODO(Stage 2): validate the liquidation proxy")


@app.command()
def backtest(
    variant: str = typer.Option(
        "hardened",
        "--variant",
        help="Backtester mode: naive, hardened, or a single flaw (C1-C7).",
    ),
    symbol: str | None = SymbolOpt,
    fold: int | None = FoldOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 3: run the event-driven backtester in naive, hardened or single-flaw mode."""
    raise NotImplementedError("TODO(Stage 3): run the backtester")


@app.command("train-classifier")
def train_classifier(
    model: str = typer.Option("lightgbm", "--model", help="logistic or lightgbm."),
    fold: int | None = FoldOpt,
    seed: int = SeedOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 4: train the cascade-vs-reversal classifier per fold."""
    raise NotImplementedError("TODO(Stage 4): train the cascade-vs-reversal classifier")


@app.command("train-rl")
def train_rl(
    variant: str = typer.Option(
        "B", "--variant", help="Training variant: A (naive), B (hardened) or C1-C7."
    ),
    fold: int | None = FoldOpt,
    seed: int = SeedOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 5: train a PPO policy on CascadeEnv."""
    raise NotImplementedError("TODO(Stage 5): train a PPO policy")


@app.command()
def evaluate(
    variant: str = typer.Option(
        "B", "--variant", help="Training variant: A (naive), B (hardened) or C1-C7."
    ),
    fold: int | None = FoldOpt,
    seed: int = SeedOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 5: evaluate trained policies and compute the exploit gap."""
    raise NotImplementedError("TODO(Stage 5): evaluate policies and compute the exploit gap")


@app.command()
def holdout(
    confirm_frozen: bool = typer.Option(
        False,
        "--confirm-frozen",
        help="Confirm that code and every configuration are frozen.",
    ),
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 6: run the locked holdout (Jun-Nov 2026) exactly once, after every config is frozen.

    Refuses to run without --confirm-frozen or with uncommitted changes in the git tree.
    """
    if not confirm_frozen:
        typer.echo(
            "Refusing to run the holdout: pass --confirm-frozen once code and every "
            "configuration are frozen. The holdout is run exactly once.",
            err=True,
        )
        raise typer.Exit(code=1)
    if not git_tree_is_clean():
        typer.echo(
            "Refusing to run the holdout: the git working tree is not clean. "
            "Commit or discard all changes first.",
            err=True,
        )
        raise typer.Exit(code=1)
    raise NotImplementedError("TODO(Stage 6): run the locked holdout once")


@app.command()
def report(
    stage: int | None = typer.Option(None, "--stage", min=1, max=7, help="Stage to report on."),
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 7: build the committed tables and plots for the write-up."""
    raise NotImplementedError("TODO(Stage 7): build report tables and plots")


if __name__ == "__main__":
    app()
