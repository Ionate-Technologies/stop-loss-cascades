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


ARCHIVE_DATASETS = ("aggTrades", "klines", "metrics", "liquidationSnapshot")
FUNDING_DATASET = "fundingRate"
DEFAULT_RAW_DIR = Path("data") / "raw"


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code=1)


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
    raw_dir: Path = typer.Option(
        DEFAULT_RAW_DIR, "--raw-dir", help="Root of raw storage (gitignored)."
    ),
    read_back: bool = typer.Option(
        False, "--read-back", help="aggTrades only: read each verified zip and print a summary."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Re-download existing files."),
) -> None:
    """Stage 0-1: download Binance public data with checksum verification.

    Daily archive files are stored untouched under --raw-dir, mirroring the layout of
    data.binance.vision, and each zip is checked against its published sha256.
    """
    from datetime import UTC, timedelta
    from urllib.error import URLError

    from stop_loss_cascades.config import load_assets
    from stop_loss_cascades.data import checksum as checksum_mod
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data.parquet import read_agg_trades_zip

    if dataset not in (*ARCHIVE_DATASETS, FUNDING_DATASET):
        raise _fail(f"unknown dataset {dataset!r}")
    if start is None:
        raise _fail("--start is required (YYYY-MM-DD)")
    first = start.date()
    last = end.date() if end is not None else first
    if last < first:
        raise _fail("--end is before --start")
    if read_back and dataset != "aggTrades":
        raise _fail("--read-back supports aggTrades only")

    symbols = [symbol] if symbol else [s.symbol for s in load_assets(config_dir).symbols]

    if dataset == FUNDING_DATASET:
        start_ms = int(datetime.combine(first, datetime.min.time(), UTC).timestamp() * 1000)
        end_day = last + timedelta(days=1)
        end_ms = int(datetime.combine(end_day, datetime.min.time(), UTC).timestamp() * 1000)
        for sym in symbols:
            try:
                funding = download_mod.fetch_funding_history(sym, start_ms, end_ms)
            except (URLError, ValueError) as exc:
                raise _fail(f"{sym} funding history: {exc}") from exc
            out = raw_dir / "futures" / "um" / FUNDING_DATASET / sym
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"{sym}-{FUNDING_DATASET}-{first}_{last}.parquet"
            funding.write_parquet(path)
            typer.echo(f"wrote {funding.height} funding rows to {path}")
        return

    archive_dataset = download_mod.Dataset(dataset)
    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    for sym in symbols:
        for day in days:
            try:
                zip_url = download_mod.archive_url(archive_dataset, sym, day)
                sum_url = download_mod.archive_url(archive_dataset, sym, day, checksum=True)
                zip_path = download_mod.download_file(zip_url, raw_dir, overwrite=overwrite)
                sum_path = download_mod.download_file(sum_url, raw_dir, overwrite=overwrite)
            except (URLError, ValueError) as exc:
                raise _fail(f"{sym} {dataset} {day}: {exc}") from exc
            if not checksum_mod.verify_zip(zip_path, sum_path):
                zip_path.unlink()
                sum_path.unlink()
                raise _fail(f"checksum mismatch, file discarded: {zip_path}")
            typer.echo(f"verified {zip_path}")
            if read_back:
                trades = read_agg_trades_zip(zip_path)
                if trades.is_empty():
                    raise _fail(f"no rows in {zip_path}")
                first_ts = datetime.fromtimestamp(trades["ts_ms"].min() / 1000, UTC)
                last_ts = datetime.fromtimestamp(trades["ts_ms"].max() / 1000, UTC)
                typer.echo(
                    f"read back {trades.height} rows, "
                    f"{first_ts:%Y-%m-%d %H:%M:%S} to {last_ts:%Y-%m-%d %H:%M:%S} UTC"
                )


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
