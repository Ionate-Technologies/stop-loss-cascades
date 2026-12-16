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
    steps = assets.all_round_number_steps
    max_multiple = load_levels(config_dir).levels.round_number.max_multiple
    symbols = [symbol] if symbol else list(assets.round_number_steps)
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


def _excluded_days(
    store, market: str, config_dir: Path, first, last, symbol: str | None = None
) -> dict[str, set]:
    """Symbol -> days the quality checks exclude (or that are missing) in ``[first, last]``."""
    from stop_loss_cascades.config import load_assets
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import pipeline, quality

    assets = load_assets(config_dir)
    stats = pipeline.load_day_stats(store, download_mod.Market(market))
    excluded: dict[str, set] = {}
    for sym in _market_symbols(market, symbol, config_dir):
        results = quality.day_qualities(
            stats,
            {sym: (first, last)},
            gap_rule=assets.gap_rule_for(market, sym),
            keep_days={(k.symbol, k.date): (k.check, k.reason) for k in assets.quality.keep_days},
        )
        excluded[sym] = {r.day for r in results if r.excluded}
    return excluded


def _development_window(config_dir: Path, start: datetime | None, end: datetime | None):
    """The requested period, refused if it reaches into the locked holdout."""
    from stop_loss_cascades.config import load_assets

    window = load_assets(config_dir).window
    first = start.date() if start else window.data_start
    last = end.date() if end else window.development_end
    if last > window.development_end:
        raise _fail(
            f"the holdout starts on {window.holdout_start}; this command may not read past "
            f"{window.development_end}"
        )
    if last < first:
        raise _fail("--end is before --start")
    return first, last


@app.command("detect-events")
def detect_events(
    symbol: str | None = SymbolOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
    force: bool = typer.Option(False, "--force", help="Rebuild months that are already built."),
) -> None:
    """Stage 2: detect break events and describe control candidates, one month at a time.

    Writes the event table (with outcomes, labels, the liquidation proxy and the
    fixed-rule trade) and the control candidates. Development period only.
    """
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import parquet, pipeline
    from stop_loss_cascades.events import build
    from stop_loss_cascades.events.params import EventParams

    first, last = _development_window(config_dir, start, end)
    config = load_config(config_dir)
    params = EventParams.from_config(config)
    symbols = _market_symbols("um", symbol, config_dir)
    store = _open_store(work_dir, s3, config_dir)
    commit = parquet.current_commit()
    excluded = _excluded_days(
        store, "um", config_dir, config.assets.window.data_start, last, symbol
    )

    counts: dict[str, int] = {}
    for sym in symbols:
        levels_path = (
            pipeline.processed_dir(store, download_mod.Market.USD_M, "levels", sym)
            / "levels.parquet"
        )
        local = store.fetch(levels_path)
        if local is None:
            raise _fail(f"{sym}: no level table found; run build-levels first")
        levels = pl_read(local)
        funding = pipeline.load_funding(store, sym)
        for month in download_mod.month_starts(first, last):
            status = build.build_events_month(
                store, sym, month, params, levels, funding, excluded.get(sym, set()),
                first, last, commit, force=force,
            )  # fmt: skip
            counts[status] = counts.get(status, 0) + 1
            typer.echo(f"{status} {sym} events {month:%Y-%m}")
    typer.echo("done: " + ", ".join(f"{n} {status}" for status, n in sorted(counts.items())))


def pl_read(path: Path):
    """Read a Parquet file (kept out of module import time)."""
    import polars as pl

    return pl.read_parquet(path)


@app.command("validate-proxy")
def validate_proxy(
    symbol: str | None = SymbolOpt,
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
    force: bool = typer.Option(False, "--force", help="Rebuild months that are already built."),
) -> None:
    """Stage 2: validate the liquidation proxy against coin-margined snapshots.

    Builds the proxy and the liquidated quantity per 5-minute window for each
    validation contract, then prints the rank correlation and the H2 input it selects.
    """
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import parquet
    from stop_loss_cascades.events import build, study
    from stop_loss_cascades.events.params import EventParams

    config = load_config(config_dir)
    params = EventParams.from_config(config)
    validation = config.events.liquidation_proxy.validation
    symbols = _market_symbols("cm", symbol, config_dir)
    store = _open_store(work_dir, s3, config_dir)
    commit = parquet.current_commit()
    for sym in symbols:
        for month in download_mod.month_starts(validation.start, validation.end):
            status = build.build_proxy_windows_month(
                store, sym, month, params, validation.start, validation.end, commit, force=force
            )
            typer.echo(f"{status} {sym} proxy windows {month:%Y-%m}")
    windows = build.load_dataset(store, download_mod.Market.COIN_M, "proxy_windows", symbols)
    table, summary = study.proxy_tables(windows, validation.min_rho)
    for row in table.iter_rows(named=True):
        typer.echo(f"{row['symbol']}: rho {row['rho_proxy']:.3f} over {row['n_windows']} windows")
    typer.echo(
        f"overall rho {summary['rho']:.3f} (threshold {summary['threshold']}): "
        f"H2 uses {summary['h2_input']}"
    )


@app.command("event-study")
def event_study(
    seed: int = SeedOpt,
    resamples: int | None = typer.Option(
        None, "--resamples", help="Bootstrap resamples. Default: the configured 10,000."
    ),
    out: Path = typer.Option(Path("reports"), "--out", help="Reports folder."),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 2: draw matched controls, answer RQ1 and RQ4, and write reports/stage2/."""
    import polars as pl

    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import parquet, pipeline
    from stop_loss_cascades.eval import reports
    from stop_loss_cascades.events import build, controls, report, study
    from stop_loss_cascades.events.params import EventParams

    config = load_config(config_dir)
    params = EventParams.from_config(config)
    statistics = config.folds.statistics
    fold = next(f for f in config.folds.folds if f.id == config.events.fixed_rule.choose_on_fold)
    settings = study.StudySettings(
        n_resamples=resamples or statistics.bootstrap.resamples,
        confidence=statistics.bootstrap.confidence_level,
        fdr=statistics.benjamini_hochberg_fdr,
        seed=seed,
        rule_train_start=fold.train_start,
        rule_train_end=fold.train_end,
    )
    market = download_mod.Market.USD_M
    symbols = _market_symbols("um", None, config_dir)
    store = _open_store(work_dir, s3, config_dir)
    commit = parquet.current_commit()

    events = build.load_dataset(store, market, "events", symbols)
    if events.is_empty():
        raise _fail("no events found; run detect-events first")
    events = events.sort("symbol", "ts_ms")
    chosen_controls = []
    for sym in symbols:
        own = events.filter(pl.col("symbol") == sym)
        candidates = pipeline.load_month_parts(store, market, "candidates", sym)
        drawn = controls.draw_controls(own, candidates, seed, params)
        target = pipeline.processed_dir(store, market, "controls", sym) / "controls.parquet"
        parquet.write_parquet(drawn, target)
        part = store.root / pipeline.PROCESSED / "_manifest" / "um" / "controls" / sym
        pipeline.finish(store, part / "all.parquet", [target], commit)
        chosen_controls.append(drawn)
        typer.echo(f"{sym}: {own.height} events, {drawn.height} controls")
    all_controls = pl.concat(chosen_controls)

    counts = study.event_counts(events)
    rq1 = study.rq1_table(events, all_controls, params, settings)
    horizons = study.horizon_table(events, all_controls, params, settings)
    labels = study.label_table(events)
    rq4, rq4_difference = study.rq4_table(events, all_controls, params, settings)
    chosen, rule_choice = study.choose_retracement(events, params, settings)
    rule, trades = study.fixed_rule_table(events, chosen, params, settings)

    proxy = proxy_summary = None
    contracts = _market_symbols("cm", None, config_dir)
    windows = build.load_dataset(store, download_mod.Market.COIN_M, "proxy_windows", contracts)
    if not windows.is_empty():
        proxy, proxy_summary = study.proxy_tables(
            windows, config.events.liquidation_proxy.validation.min_rho
        )

    tables = {
        "event_counts": counts,
        "rq1": rq1,
        "horizons": horizons,
        "labels": labels,
        "rq4": rq4,
        "fixed_rule_choice": rule_choice,
        "fixed_rule": rule,
    }
    if proxy is not None:
        tables["proxy_validation"] = proxy
    for name, table in tables.items():
        reports.write_table(table, report.STAGE, name, out)
    report.plot_events_vs_controls(horizons, out)
    report.plot_effect_sizes(rq4, out)
    report.plot_fixed_rule(trades, params.capital_usd, out)

    matched = all_controls["event_id"].n_unique()
    first_day = parquet.day_of(int(events["ts_ms"].min()))
    last_day = parquet.day_of(int(events["ts_ms"].max()))
    summary = report.write_summary(
        out,
        params=params,
        settings=settings,
        counts=counts,
        rq1=rq1,
        horizons=horizons,
        labels=labels,
        rq4=rq4,
        rq4_difference=rq4_difference,
        rule_choice=rule_choice,
        rule=rule,
        proxy=proxy,
        proxy_summary=proxy_summary,
        period=(first_day.isoformat(), last_day.isoformat()),
        n_unmatched=events.height - matched,
    )
    for sym in symbols:
        n = events.filter(pl.col("symbol") == sym).height
        note = "" if n >= settings.min_events_per_asset else "  (below the 300-event minimum)"
        typer.echo(f"{sym}: {n} events{note}")
    typer.echo(f"wrote {summary}")


@app.command()
def backtest(
    symbol: str | None = SymbolOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
    force: bool = typer.Option(False, "--force", help="Rebuild months that are already built."),
) -> None:
    """Stage 3: replay the fixed rule on the trade tape, hardened and with each change.

    Runs the hardened engine, the fee, latency and impact sensitivities and the flaws the
    rule can meet, on every Stage 2 event. Development period only.
    """
    import time

    from stop_loss_cascades.backtest import build, rule
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import parquet, pipeline

    first, last = _development_window(config_dir, start, end)
    config = load_config(config_dir)
    settings = rule.scenarios(config.costs)
    store = _open_store(work_dir, s3, config_dir)
    commit = parquet.current_commit()
    excluded = _excluded_days(
        store, "um", config_dir, config.assets.window.data_start, last, symbol
    )
    for sym in _market_symbols("um", symbol, config_dir):
        began = time.monotonic()
        funding = pipeline.load_funding(store, sym)
        for month in download_mod.month_starts(first, last):
            status = build.build_rule_month(
                store,
                sym,
                month,
                settings,
                config.events.fixed_rule.chosen_retracement,
                buffer=config.events.break_event.threshold_bps / 10_000,
                horizon_ms=config.events.horizons.primary_min * 60_000,
                funding=funding,
                unusable=excluded.get(sym, set()),
                last_allowed=last,
                commit=commit,
                force=force,
            )
            typer.echo(f"{status} {sym} rule trades {month:%Y-%m}")
        typer.echo(f"{sym}: {time.monotonic() - began:.0f} s")


@app.command("backtest-report")
def backtest_report(
    seed: int = SeedOpt,
    resamples: int | None = typer.Option(
        None, "--resamples", help="Bootstrap resamples. Default: the configured 10,000."
    ),
    out: Path = typer.Option(Path("reports"), "--out", help="Reports folder."),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 3: compare the engine with Stage 2 and write reports/stage3/."""
    import polars as pl

    from stop_loss_cascades.backtest import build as rule_build
    from stop_loss_cascades.backtest import report, study
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.eval import reports
    from stop_loss_cascades.events import build
    from stop_loss_cascades.events import study as event_study_mod

    config = load_config(config_dir)
    statistics = config.folds.statistics
    rule = config.events.fixed_rule
    fold = config.folds.fold(rule.choose_on_fold)
    settings = event_study_mod.StudySettings(
        n_resamples=resamples or statistics.bootstrap.resamples,
        confidence=statistics.bootstrap.confidence_level,
        fdr=statistics.benjamini_hochberg_fdr,
        seed=seed,
        rule_train_start=fold.train_start,
        rule_train_end=fold.train_end,
    )
    market = download_mod.Market.USD_M
    symbols = _market_symbols("um", None, config_dir)
    store = _open_store(work_dir, s3, config_dir)
    trades = build.load_dataset(store, market, rule_build.DATASET, symbols)
    events = build.load_dataset(store, market, "events", symbols)
    if trades.is_empty() or events.is_empty():
        raise _fail("no rule trades found; run detect-events and backtest first")

    taken = study.one_position_at_a_time(trades)
    steps = pl.col("scenario").str.starts_with("match_")
    table = study.scenario_table(taken.filter(~steps), settings)
    key = build.rule_key(rule.chosen_retracement)
    before = event_study_mod.sequence_trades(events.sort("symbol", "ts_ms"), key)
    comparison = study.stage2_comparison(
        taken.filter(pl.col("scenario") == "hardened"), before, key
    )
    reports.write_table(table, report.STAGE, "scenarios", out)
    reports.write_table(comparison, report.STAGE, "stage2_comparison", out)
    walk = study.stage2_walk(taken, comparison)
    reports.write_table(walk, report.STAGE, "stage2_walk", out)
    report.plot_scenarios(table, out)
    summary = report.write_summary(out, table, comparison, walk, rule.chosen_retracement)
    for row in comparison.iter_rows(named=True):
        typer.echo(
            f"{row['symbol']}: Stage 2 {row['stage2_net_bps']:.2f} bps, "
            f"engine {row['stage3_net_bps']:.2f} bps ({row['relative_difference']:+.1%})"
        )
    typer.echo(f"wrote {summary}")


@app.command("build-episodes")
def build_episodes(
    symbol: str | None = SymbolOpt,
    start: datetime | None = StartOpt,
    end: datetime | None = EndOpt,
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
    force: bool = typer.Option(False, "--force", help="Rebuild months that are already built."),
) -> None:
    """Stage 4: market features and trades of every break event, one month at a time."""
    from stop_loss_cascades.backtest.costs import CostParams
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import parquet, pipeline
    from stop_loss_cascades.rl import episode_build

    first, last = _development_window(config_dir, start, end)
    config = load_config(config_dir)
    store = _open_store(work_dir, s3, config_dir)
    commit = parquet.current_commit()
    excluded = _excluded_days(
        store, "um", config_dir, config.assets.window.data_start, last, symbol
    )
    for sym in _market_symbols("um", symbol, config_dir):
        klines = pipeline.load_month_parts(store, download_mod.Market.USD_M, "klines", sym)
        for month in download_mod.month_starts(first, last):
            status = episode_build.build_episodes_month(
                store,
                sym,
                month,
                buffer=config.events.break_event.threshold_bps / 10_000,
                costs=CostParams.from_config(config.costs),
                klines=klines,
                unusable=excluded.get(sym, set()),
                last_allowed=last,
                commit=commit,
                force=force,
            )
            typer.echo(f"{status} {sym} episodes {month:%Y-%m}")


@app.command("cache-episodes")
def cache_episodes(
    symbol: str | None = SymbolOpt,
    universe: bool = typer.Option(
        False, "--universe", help="All 20 coins of the survivorship universe (variant C6)."
    ),
    out: Path = typer.Option(Path("data") / "episode_cache", "--out", help="Cache folder."),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 4: join the built episodes into the flat files the environment maps."""
    from stop_loss_cascades.config import load_assets
    from stop_loss_cascades.rl import episode_build
    from stop_loss_cascades.rl.episode_cache import EpisodeCache

    store = _open_store(work_dir, s3, config_dir)
    symbols = _market_symbols("um", symbol, config_dir)
    if universe:
        symbols = [x.symbol for x in load_assets(config_dir).survivorship_universe]
    try:
        episode_build.write_cache(store, symbols, out)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    cache = EpisodeCache.open(out)
    typer.echo(f"wrote {out}: {len(cache)} episodes, {len(cache.tape[0])} trades")


@app.command("predictability-report")
def predictability_report(
    cache: Path = typer.Option(
        Path("data") / "episode_cache", "--cache", help="Folder written by cache-episodes."
    ),
    seed: int = SeedOpt,
    resamples: int | None = typer.Option(
        None, "--resamples", help="Bootstrap resamples. Default: the configured 10,000."
    ),
    out: Path = typer.Option(Path("reports"), "--out", help="Reports folder."),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 4: the classifier check (RQ2) and the H2 test; writes reports/stage4/."""
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import download as download_mod
    from stop_loss_cascades.data import parquet
    from stop_loss_cascades.eval import reports
    from stop_loss_cascades.events import build, forced_flow
    from stop_loss_cascades.models import classifier
    from stop_loss_cascades.models import report as stage_report
    from stop_loss_cascades.rl.episode_cache import EVENTS_FILE, EpisodeCache

    if not (cache / EVENTS_FILE).exists():
        raise _fail(f"no episode cache in {cache}; run build-episodes and cache-episodes first")
    config = load_config(config_dir)
    bootstrap = config.folds.statistics.bootstrap
    settings = (resamples or bootstrap.resamples, bootstrap.confidence_level, seed)
    store = _open_store(work_dir, s3, config_dir)
    symbols = _market_symbols("um", None, config_dir)

    features = classifier.break_features(EpisodeCache.open(cache))
    predictions = classifier.predict_folds(features, config.folds, seed)
    path = build.processed_file(store, "um", "classifier_predictions", "predictions.parquet")
    store.publish(parquet.write_parquet(predictions, path))
    auc, *judged = classifier.auc_table(predictions, *settings)
    assets = classifier.asset_table(predictions)
    events = build.load_dataset(store, download_mod.Market.USD_M, "events", symbols)
    h2, deciding = forced_flow.h2_table(events, *settings)
    for table, name in ((auc, "auc"), (assets, "auc_by_asset"), (h2, "h2")):
        reports.write_table(table, stage_report.STAGE, name, out)
    stage_report.plot_auc(auc, out)
    stage_report.plot_h2(h2, out)
    summary = stage_report.write_summary(out, auc, tuple(judged), assets, h2, deciding)
    typer.echo(f"wrote {summary}")


CacheOpt = typer.Option(
    Path("data") / "episode_cache", "--cache", help="Folder written by cache-episodes."
)
UniverseCacheOpt = typer.Option(
    Path("data") / "universe_cache", "--universe-cache", help="Cache for C6 and B20."
)
RunsOpt = typer.Option(Path("runs"), "--runs", help="Folder for models and the run registry.")
WorkersOpt = typer.Option(1, "--workers", min=1, help="Runs at the same time, one core each.")
StepsOpt = typer.Option(None, "--steps", help="Shorten the runs, for timing only; not logged.")


@app.command("tune-rl")
def tune_rl(
    cache: Path = CacheOpt,
    runs: Path = RunsOpt,
    workers: int = WorkersOpt,
    steps: int | None = StepsOpt,
    out: Path = typer.Option(Path("reports"), "--out", help="Reports folder."),
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 5: try the 20 PPO configurations on fold 1's validation period."""
    from dataclasses import asdict

    import polars as pl

    from stop_loss_cascades.backtest.flags import HARDENED
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.eval import reports
    from stop_loss_cascades.eval.folds import Split
    from stop_loss_cascades.rl import evaluate as evaluation
    from stop_loss_cascades.rl import train

    config = load_config(config_dir)
    specs = train.with_steps(train.tuning_runs(config), steps)
    for run_id in train.run_all(specs, cache, runs, workers, config_dir):
        typer.echo(f"trained {run_id}")
    jobs = [
        evaluation.EvalJob(
            s.run_id, s.variant, s.fold, s.seed, Split.TUNE, "hardened", HARDENED,
            cache, runs / s.run_id / train.MODEL_FILE,
        )
        for s in specs
    ]  # fmt: skip
    rows, scores = [], []
    for spec, result in zip(specs, evaluation.run_jobs(jobs, workers, config_dir), strict=True):
        metrics = {
            "validation_net_bps": float(result["net_bps"].mean()),
            "validation_gross_bps": float(result["gross_bps"].mean()),
            "validation_orders": float(result["orders"].mean()),
            "validation_episodes": result.height,
        }
        scores.append(metrics["validation_net_bps"])
        rows.append({"run_id": spec.run_id, **asdict(spec.params), **metrics})
        if steps is None:
            train.register("tune", spec, runs, metrics, runs / "registry.parquet")
    chosen = train.choose(specs, scores, config.ppo.tuning.tie_bps)
    table = pl.DataFrame(rows).with_columns((pl.col("run_id") == chosen.run_id).alias("chosen"))
    reports.write_table(table, "stage5", "tuning", out)
    typer.echo(f"chosen: {chosen.run_id} {chosen.params}")


@app.command("train-rl")
def train_rl(
    variant: str | None = typer.Option(
        None, "--variant", help="A (naive), B (hardened), C1-C7 or B20. Default: all of them."
    ),
    fold: int | None = FoldOpt,
    seed: int | None = typer.Option(None, "--seed", help="One seed only."),
    final: bool = typer.Option(
        False, "--final", help="Stage 6: A and B on the whole development period instead."
    ),
    cache: Path = CacheOpt,
    universe_cache: Path = UniverseCacheOpt,
    runs: Path = RunsOpt,
    workers: int = WorkersOpt,
    steps: int | None = StepsOpt,
    config_dir: Path = ConfigDirOpt,
) -> None:
    """Stage 5: train PPO policies on CascadeEnv; finished runs are skipped."""
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.rl import train

    config = load_config(config_dir)
    planned = train.final_runs(config) if final else train.training_runs(config)
    wanted = [
        s
        for s in train.with_steps(planned, steps)
        if (variant is None or s.variant == variant)
        and (fold is None or s.fold == fold)
        and (seed is None or s.seed == seed)
    ]
    if not wanted:
        raise _fail("no run of the plan matches these options")
    for folder, specs in (
        (cache, [s for s in wanted if s.variant not in train.UNIVERSE_VARIANTS]),
        (universe_cache, [s for s in wanted if s.variant in train.UNIVERSE_VARIANTS]),
    ):
        by_id = {s.run_id: s for s in specs}
        for run_id in train.run_all(specs, folder, runs, workers, config_dir):
            if steps is None:
                stage = "final" if final else "train"
                train.register(stage, by_id[run_id], runs, {}, runs / "registry.parquet")
            typer.echo(f"trained {run_id}")


@app.command()
def evaluate(
    cache: Path = CacheOpt,
    universe_cache: Path = UniverseCacheOpt,
    runs: Path = RunsOpt,
    workers: int = WorkersOpt,
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 5: play every trained policy on its test events and store the episodes."""
    import polars as pl

    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import parquet
    from stop_loss_cascades.events import build
    from stop_loss_cascades.rl import evaluate as evaluation

    config = load_config(config_dir)
    jobs = evaluation.evaluation_jobs(config, cache, universe_cache, runs)
    missing = sorted({j.run_id for j in jobs if not j.model.exists()})
    if missing:
        raise _fail(f"not trained yet: {', '.join(missing)}")
    episodes = pl.concat(evaluation.run_jobs(jobs, workers, config_dir), how="vertical_relaxed")
    steps = evaluation.replays(episodes, config, cache, universe_cache, runs)
    curves = pl.concat(
        pl.read_csv(runs / run_id / "curve.csv").with_columns(
            pl.lit(run_id).alias("run_id"), pl.lit(variant).alias("variant")
        )
        for run_id, variant in sorted({(j.run_id, j.variant) for j in jobs})
    )
    store = _open_store(work_dir, s3, config_dir)
    for name, table in (("episodes", episodes), ("replays", steps), ("curves", curves)):
        path = build.processed_file(store, "um", "policy_results", f"{name}.parquet")
        store.publish(parquet.write_parquet(table, path))
    typer.echo(f"played {episodes.height} episodes in {len(jobs)} policy and backtester pairs")


@app.command("exploit-report")
def exploit_report(
    cache: Path = CacheOpt,
    runs: Path = RunsOpt,
    draws: int = typer.Option(100, "--draws", help="Random-entry repetitions."),
    out: Path = typer.Option(Path("reports"), "--out", help="Reports folder."),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 5: exploit gap, attribution, behaviour and baselines; writes reports/stage5/."""
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.eval import reports
    from stop_loss_cascades.rl import gap, results
    from stop_loss_cascades.rl import report as stage_report

    config = load_config(config_dir)
    store = _open_store(work_dir, s3, config_dir)
    try:
        episodes, steps, curves = results.load_results(store)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    last = max(f.id for f in config.folds.folds)
    tables = {
        "gap": gap.gap_table(episodes),
        "attribution": gap.attribution_table(episodes, last),
        "policies": gap.policy_table(episodes, config),
        "levels": gap.level_table(episodes),
        "baselines": results.baseline_table(store, episodes, cache, config, draws),
    }
    for name, table in tables.items():
        reports.write_table(table, stage_report.STAGE, name, out)
    results.log_metrics(episodes, runs / "run_results.csv")
    stage_report.plot_gap(tables["gap"], out)
    stage_report.plot_attribution(tables["attribution"], out)
    stage_report.plot_actions(tables["policies"], out)
    stage_report.plot_curves(curves, out)
    stage_report.plot_replays(steps, out)
    summary = stage_report.write_summary(
        out, tables["gap"], tables["attribution"], tables["policies"], tables["baselines"]
    )
    typer.echo(f"wrote {summary}")


def _workspace(work_dir: Path, s3: bool, config_dir: Path):
    """The isolated folder of the holdout run, reading market data from the bucket."""
    from stop_loss_cascades.config import load_assets
    from stop_loss_cascades.data import storage
    from stop_loss_cascades.holdout.run import Workspace

    if not s3:
        return Workspace(work_dir / "holdout", config_dir=config_dir)
    settings = load_assets(config_dir).storage.s3
    try:
        bucket = storage.bucket_from_env(settings.bucket_env)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    return Workspace(work_dir / "holdout", bucket, settings.region, settings.prefix, config_dir)


@app.command()
def holdout(
    confirm_frozen: bool = typer.Option(
        False,
        "--confirm-frozen",
        help="Confirm that code and every configuration are frozen.",
    ),
    rehearse: bool = typer.Option(
        False, "--rehearse", help="Run the same steps on Mar-May 2026 with the fold 4 models."
    ),
    cache: Path = CacheOpt,
    runs: Path = RunsOpt,
    workers: int = WorkersOpt,
    out: Path = typer.Option(Path("reports"), "--out", help="Reports folder."),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 6: run the locked holdout (Jun-Nov 2026) exactly once, after every config is frozen.

    Refuses to run without --confirm-frozen, with uncommitted changes in the git tree, or
    after a run that finished. --rehearse needs none of that: it uses development months.
    """
    if not rehearse and not confirm_frozen:
        typer.echo(
            "Refusing to run the holdout: pass --confirm-frozen once code and every "
            "configuration are frozen. The holdout is run exactly once.",
            err=True,
        )
        raise typer.Exit(code=1)
    if not rehearse and not git_tree_is_clean():
        typer.echo(
            "Refusing to run the holdout: the git working tree is not clean. "
            "Commit or discard all changes first.",
            err=True,
        )
        raise typer.Exit(code=1)
    from stop_loss_cascades.config import load_config
    from stop_loss_cascades.data import parquet
    from stop_loss_cascades.holdout import report as holdout_report
    from stop_loss_cascades.holdout import run as holdout_run
    from stop_loss_cascades.holdout.store import RESULTS, RunRecord

    space = _workspace(work_dir, s3, config_dir)
    if rehearse:
        plan = holdout_run.rehearsal_plan()
        results = holdout_run.run(plan, space.for_rehearsal(), cache, runs, workers)
        typer.echo(f"wrote {holdout_report.write(out, plan, *results, [])}")
        return
    plan = holdout_run.holdout_plan(load_config(config_dir))
    store = _open_store(work_dir, s3, config_dir)
    record = RunRecord(store)
    try:
        record.start(parquet.current_commit())
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    results = holdout_run.run(plan, space, cache, runs, workers)
    holdout_run.upload_results(space, store, RESULTS)
    holdout_report.write(out, plan, *results, record.attempts())
    path = holdout_report.write(out, plan, *results, record.finish())
    typer.echo(f"wrote {path}")


@app.command()
def robustness(
    rehearse: bool = typer.Option(
        False, "--rehearse", help="Use the rehearsal in place of the holdout."
    ),
    cache: Path = CacheOpt,
    runs: Path = RunsOpt,
    workers: int = WorkersOpt,
    out: Path = typer.Option(Path("reports"), "--out", help="Reports folder."),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 6: robustness splits and the Deflated Sharpe Ratio; run after the holdout."""
    from stop_loss_cascades.holdout import after

    space = _workspace(work_dir, s3, config_dir)
    space = space.for_rehearsal() if rehearse else space
    store = _open_store(work_dir, s3, config_dir)
    try:
        path = after.run(store, space, cache, runs, workers, out, rehearsal=rehearse)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"wrote {path}")


@app.command()
def report(
    out: Path = typer.Option(Path("reports"), "--out", help="Reports folder to read and write."),
) -> None:
    """Stage 7: the write-up's headline table and figures, from the committed results."""
    from stop_loss_cascades import writeup

    for path in writeup.build(out):
        typer.echo(f"wrote {path}")


@app.command("build-dataset")
def build_dataset(
    runs: Path = RunsOpt,
    out: Path = typer.Option(Path("data") / "release", "--out", help="Dataset folder to write."),
    config_dir: Path = ConfigDirOpt,
    work_dir: Path = WorkDirOpt,
    s3: bool = S3Opt,
) -> None:
    """Stage 7: the released tables and their card. Writes local files; uploads nothing."""
    from stop_loss_cascades import release
    from stop_loss_cascades.config import load_config

    store = _open_store(work_dir, s3, config_dir)
    try:
        rows = release.build(store, load_config(config_dir), runs, out, Path("reports"))
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    for name, count in rows.items():
        typer.echo(f"{name}: {count:,} rows")


if __name__ == "__main__":
    app()
