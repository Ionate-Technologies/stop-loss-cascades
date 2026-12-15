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
    market: str = typer.Option(
        "um",
        "--market",
        help="um (USD-M, the study data) or cm (coin-margined, proxy validation only).",
    ),
    frequency: str = typer.Option(
        "daily", "--frequency", help="daily or monthly archive files (aggTrades, klines)."
    ),
    to_s3: bool = typer.Option(
        False,
        "--to-s3",
        help="Upload verified files to the private bucket, skip files already there, "
        "and remove the local copy.",
    ),
    keep_local: bool = typer.Option(False, "--keep-local", help="With --to-s3: keep local files."),
    read_back: bool = typer.Option(
        False, "--read-back", help="aggTrades only: read each verified zip and print a summary."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Re-download existing files."),
) -> None:
    """Stage 0-1: download Binance public data with checksum verification.

    Archive files are stored untouched under --raw-dir, mirroring the layout of
    data.binance.vision, and each zip is checked against its published sha256. Files
    the archive does not publish are listed at the end and the command exits 1.
    """
    from datetime import UTC, timedelta
    from urllib.error import URLError

    from stop_loss_cascades.config import load_assets
    from stop_loss_cascades.data import checksum as checksum_mod
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import storage
    from stop_loss_cascades.data.parquet import read_agg_trades_zip

    if dataset not in (*ARCHIVE_DATASETS, FUNDING_DATASET):
        raise _fail(f"unknown dataset {dataset!r}")
    if market not in ("um", "cm"):
        raise _fail(f"unknown market {market!r}")
    if dataset == "liquidationSnapshot" and market == "um":
        raise _fail("the archive has no USD-M liquidation snapshots; use --market cm")
    if dataset == FUNDING_DATASET and market == "cm":
        raise _fail("funding history is fetched for USD-M only")
    if frequency not in ("daily", "monthly"):
        raise _fail(f"unknown frequency {frequency!r}")
    if frequency == "monthly" and dataset not in ("aggTrades", "klines"):
        raise _fail(f"{dataset} has no monthly files")
    if start is None:
        raise _fail("--start is required (YYYY-MM-DD)")
    first = start.date()
    last = end.date() if end is not None else first
    if last < first:
        raise _fail("--end is before --start")
    if read_back and dataset != "aggTrades":
        raise _fail("--read-back supports aggTrades only")

    assets = load_assets(config_dir)
    if symbol:
        symbols = [symbol]
    elif market == "cm":
        from stop_loss_cascades.config import load_events

        contracts = load_events(config_dir).liquidation_proxy.validation.contracts
        symbols = list(contracts.values())
    else:
        symbols = [s.symbol for s in assets.symbols]

    client = None
    bucket = ""
    prefix = assets.storage.s3.prefix
    if to_s3:
        try:
            bucket = storage.bucket_from_env(assets.storage.s3.bucket_env)
        except ValueError as exc:
            raise _fail(str(exc)) from exc
        client = storage.make_client(assets.storage.s3.region)

    def in_s3(path: Path) -> bool:
        return client is not None and storage.object_exists(
            client, bucket, storage.raw_key(path, raw_dir, prefix)
        )

    def store(*paths: Path) -> None:
        if client is None:
            return
        for path in paths:
            storage.upload_file(client, path, bucket, storage.raw_key(path, raw_dir, prefix))
        if not keep_local:
            for path in paths:
                path.unlink()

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
            store(path)
        return

    archive_dataset = download_mod.Dataset(dataset)
    archive_frequency = download_mod.Frequency(frequency)
    archive_market = download_mod.Market(market)
    if archive_frequency is download_mod.Frequency.MONTHLY:
        periods = download_mod.month_starts(first, last)
    else:
        periods = [first + timedelta(days=n) for n in range((last - first).days + 1)]

    missing: list[str] = []
    done = skipped = 0
    for sym in symbols:
        for day in periods:
            try:
                zip_url = download_mod.archive_url(
                    archive_dataset, sym, day, archive_frequency, market=archive_market
                )
                sum_url = download_mod.archive_url(
                    archive_dataset,
                    sym,
                    day,
                    archive_frequency,
                    market=archive_market,
                    checksum=True,
                )
            except ValueError as exc:
                raise _fail(str(exc)) from exc
            zip_path = download_mod.raw_path(zip_url, raw_dir)
            sum_path = download_mod.raw_path(sum_url, raw_dir)
            if to_s3 and not overwrite and in_s3(zip_path) and in_s3(sum_path):
                skipped += 1
                continue

            verified = False
            for attempt in (1, 2):
                try:
                    force = overwrite or attempt == 2
                    download_mod.download_file(zip_url, raw_dir, overwrite=force)
                    download_mod.download_file(sum_url, raw_dir, overwrite=force)
                except URLError as exc:
                    if download_mod.is_missing(exc):
                        missing.append(zip_url)
                        typer.echo(f"missing (404): {zip_url}")
                        break
                    raise _fail(f"{sym} {dataset} {day}: {exc}") from exc
                if checksum_mod.verify_zip(zip_path, sum_path):
                    verified = True
                    break
                zip_path.unlink()
                sum_path.unlink()
            else:
                raise _fail(f"checksum mismatch after a second download, discarded: {zip_path}")
            if not verified:
                continue

            done += 1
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
            store(zip_path, sum_path)

    typer.echo(f"done: {done} verified, {skipped} already in S3, {len(missing)} missing")
    if missing:
        raise typer.Exit(code=1)


DEFAULT_WORK_DIR = Path("data")
S3Opt = typer.Option(
    False,
    "--s3",
    help="Read inputs from and write outputs to the private bucket; drop local copies.",
)
WorkDirOpt = typer.Option(DEFAULT_WORK_DIR, "--work-dir", help="Work folder (gitignored).")
MarketOpt = typer.Option("um", "--market", help="um (USD-M) or cm (coin-margined validation).")


def _open_store(work_dir: Path, s3: bool, config_dir: Path):
    """Build the pipeline store, attached to the bucket when ``s3`` is set."""
    from stop_loss_cascades.config import load_assets
    from stop_loss_cascades.data import storage
    from stop_loss_cascades.data.pipeline import Store

    if not s3:
        return Store(root=work_dir)
    settings = load_assets(config_dir).storage.s3
    try:
        bucket = storage.bucket_from_env(settings.bucket_env)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    client = storage.make_client(settings.region)
    return Store(root=work_dir, client=client, bucket=bucket, prefix=settings.prefix)


def _market_symbols(market: str, symbol: str | None, config_dir: Path) -> list[str]:
    from stop_loss_cascades.config import load_assets, load_events

    if market not in ("um", "cm"):
        raise _fail(f"unknown market {market!r}")
    if symbol:
        return [symbol]
    if market == "cm":
        return list(load_events(config_dir).liquidation_proxy.validation.contracts.values())
    return [s.symbol for s in load_assets(config_dir).symbols]


@app.command("build-parquet")
def build_parquet(
    dataset: str = typer.Option("trades", "--dataset", help="trades, klines or metrics."),
    market: str = MarketOpt,
    symbol: str | None = SymbolOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
    force: bool = typer.Option(False, "--force", help="trades only: rebuild built months."),
) -> None:
    """Stage 1: convert verified raw zips to Parquet, one symbol-month at a time.

    The trades step also builds the 1-second table and the per-day quality checks; it
    reads the symbol's converted metrics for open interest, so convert metrics first.
    A month that is already built is skipped.
    """
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import parquet, pipeline

    if dataset not in ("trades", "klines", "metrics"):
        raise _fail(f"unknown dataset {dataset!r}")
    if start is None or end is None:
        raise _fail("--start and --end are required (YYYY-MM-DD)")
    if end < start:
        raise _fail("--end is before --start")
    symbols = _market_symbols(market, symbol, config_dir)
    store = _open_store(work_dir, s3, config_dir)
    archive_market = download_mod.Market(market)
    months = download_mod.month_starts(start.date(), end.date())
    commit = parquet.current_commit()

    counts: dict[str, int] = {}
    for sym in symbols:
        metrics = funding = carry = None
        if dataset == "trades":
            metrics = pipeline.load_month_parts(store, archive_market, "metrics", sym)
            if metrics.is_empty():
                typer.echo(f"{sym}: no converted metrics found; open interest will be null")
                metrics = None
            funding = pipeline.load_funding(store, sym) if market == "um" else None
            carry = pipeline.previous_carry(store, archive_market, sym, months[0])
        for month in months:
            try:
                if dataset == "klines":
                    status = pipeline.build_klines_month(store, archive_market, sym, month, commit)
                elif dataset == "metrics":
                    status = pipeline.build_metrics_month(store, archive_market, sym, month, commit)
                else:
                    status, carry = pipeline.build_trades_month(
                        store,
                        archive_market,
                        sym,
                        month,
                        commit,
                        metrics=metrics,
                        funding=funding,
                        carry=carry,
                        force=force,
                    )
            except ValueError as exc:
                raise _fail(f"{sym} {dataset} {month:%Y-%m}: {exc}") from exc
            counts[status] = counts.get(status, 0) + 1
            typer.echo(f"{status} {sym} {dataset} {month:%Y-%m}")
    summary = ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
    typer.echo(f"done: {summary}")


@app.command("build-manifest")
def build_manifest(
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 1: join all manifest parts (file hash, row count, build commit) into one file."""
    from stop_loss_cascades.data import pipeline

    store = _open_store(work_dir, s3, config_dir)
    try:
        manifest = pipeline.build_manifest(store)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    total = manifest["row_count"].sum()
    typer.echo(f"manifest: {manifest.height} files, {total} rows")


@app.command("quality-report")
def quality_report(
    market: str = MarketOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    out: Path = typer.Option(
        Path("reports") / "stage1" / "data_quality.md", "--out", help="Markdown report to write."
    ),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 1: write the data-quality report and the list of excluded days."""
    from stop_loss_cascades.config import load_assets
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import pipeline, quality

    if start is None or end is None:
        raise _fail("--start and --end are required (YYYY-MM-DD)")
    symbols = _market_symbols(market, None, config_dir)
    rules = load_assets(config_dir).quality
    gap_rule = rules.gap_rule.get(market, True)
    keep_days = {(k.symbol, k.date): (k.check, k.reason) for k in rules.keep_days}
    store = _open_store(work_dir, s3, config_dir)
    stats = pipeline.load_day_stats(store, download_mod.Market(market))
    if stats.is_empty():
        raise _fail("no quality results found; run build-parquet --dataset trades first")
    windows = {sym: (start.date(), end.date()) for sym in symbols}
    results = quality.day_qualities(stats, windows, gap_rule=gap_rule, keep_days=keep_days)
    label = "USD-M study assets" if market == "um" else "coin-margined validation contracts"
    title = f"Data quality: {label}, {start:%Y-%m-%d} to {end:%Y-%m-%d}"
    path = quality.write_quality_report(results, out, title=title, gap_rule=gap_rule)
    excluded = sum(r.excluded for r in results)
    typer.echo(f"wrote {path}: {excluded} of {len(results)} symbol-days excluded")


@app.command("build-levels")
def build_levels(
    symbol: str | None = SymbolOpt,
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 1: build the level table, each level with an available_from timestamp.

    Reads the converted 1m klines of each symbol (all months) and writes one level
    table per symbol, with a manifest entry.
    """
    from stop_loss_cascades.config import load_assets, load_levels
    from stop_loss_cascades.data import parquet, pipeline

    assets = load_assets(config_dir)
    steps = assets.round_number_steps
    max_multiple = load_levels(config_dir).levels.round_number.max_multiple
    symbols = [symbol] if symbol else list(steps)
    store = _open_store(work_dir, s3, config_dir)
    commit = parquet.current_commit()
    for sym in symbols:
        if sym not in steps:
            raise _fail(f"{sym} has no round_number_step in assets.yaml")
        try:
            table = pipeline.build_levels_symbol(
                store, sym, commit, step=steps[sym], max_multiple=max_multiple
            )
        except ValueError as exc:
            raise _fail(str(exc)) from exc
        counts = table.group_by("level_type").len().sort("level_type")
        summary = ", ".join(f"{name} {n}" for name, n in counts.iter_rows())
        typer.echo(f"{sym}: {table.height} levels ({summary})")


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
    """Stage 2: validate the liquidation proxy against coin-margined snapshots."""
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
