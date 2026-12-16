# Scripts

`slc.py` runs the stage commands: `uv run python scripts/slc.py --help`, or `uv run slc --help`.

| Command | Stage | Purpose |
| --- | --- | --- |
| `download` | 0-1 | Download Binance public data with checksum verification |
| `build-parquet` | 1 | Convert raw zips to Parquet; build the 1-second table and run the quality checks |
| `build-manifest` | 1 | Join the file hashes and row counts into one manifest |
| `quality-report` | 1 | Write the data-quality report and the excluded-day list |
| `build-levels` | 1 | Build the level table |
| `detect-events` | 2 | Detect break events and draw matched controls |
| `validate-proxy` | 2 | Validate the liquidation proxy against snapshots |
| `event-study` | 2 | Draw matched controls, answer RQ1 and RQ4, write `reports/stage2/` |
| `backtest` | 3 | Run the naive, hardened or single-flaw backtester |
| `build-episodes` | 4 | Market features and trades of every break event |
| `cache-episodes` | 4 | Join the episodes into the files the environment maps |
| `predictability-report` | 4 | The classifier check (RQ2) and the H2 test |
| `tune-rl` | 5 | Try the 20 PPO configurations on the validation period |
| `train-rl` | 5 | Train the PPO policies, in parallel |
| `evaluate` | 5 | Play every trained policy on its test events |
| `exploit-report` | 5 | Exploit gap, attribution, baselines; write `reports/stage5/` |
| `holdout` | 6 | Run the locked holdout once (needs `--confirm-frozen` and a clean git tree); `--rehearse` runs the same steps on development months |
| `robustness` | 6 | Robustness splits and the Deflated Sharpe Ratio, after the holdout |
| `report` | 7 | Build report tables and plots |

`download`, `build-parquet`, `build-manifest`, `quality-report`, `build-levels`, `detect-events`, `validate-proxy`, `event-study`, `backtest`, `build-episodes`, `cache-episodes` and `predictability-report`, `tune-rl`, `train-rl`, `evaluate`, `exploit-report`, `holdout` and `robustness` work. `report` is still a stub that raises `NotImplementedError`.

Two more scripts belong to Stage 4: `env_speed.py` measures steps a second on a built cache, and `predictability_checks.py` writes the exploratory checks in `reports/stage4/`.

## Stage 0 check: one day of trades

```
uv run slc download --symbol BTCUSDT --start 2024-01-01 --read-back
```

This fetches the daily aggTrades zip and its `.CHECKSUM` file into `data/raw/` (gitignored), compares the zip's sha256 with the published one, and prints the row count and time range read back from the zip. A file that fails its checksum is deleted and the command exits with an error. `--dataset` selects `klines`, `metrics`, `liquidationSnapshot` or `fundingRate` instead.

## Stage 1: the full window, into S3

Run on the EC2 data instance, with `SLC_S3_BUCKET` set and the instance role providing access. `--to-s3` uploads each verified file to `s3://$SLC_S3_BUCKET/stop-loss-cascades/raw/`, removes the local copy, and skips files already in the bucket, so an interrupted run can simply be started again. Without `--symbol` every asset in `configs/assets.yaml` is fetched.

```
uv run slc download --dataset aggTrades --frequency monthly --start 2022-01-01 --end 2026-11-30 --to-s3
uv run slc download --dataset klines --frequency monthly --start 2021-01-01 --end 2026-11-30 --to-s3
uv run slc download --dataset metrics --start 2022-01-01 --end 2026-11-30 --to-s3
uv run slc download --dataset fundingRate --start 2022-01-01 --end 2026-11-30 --to-s3
```

The liquidation-proxy validation uses coin-margined contracts (see [docs/data.md](../docs/data.md)). `--market cm` fetches them, defaulting to the four validation contracts:

```
uv run slc download --market cm --dataset liquidationSnapshot --start 2023-06-25 --end 2024-10-14 --to-s3
uv run slc download --market cm --dataset metrics --start 2023-06-25 --end 2024-10-14 --to-s3
uv run slc download --market cm --dataset aggTrades --frequency monthly --start 2023-06-25 --end 2024-10-14 --to-s3
```

`fundingRate` must be run from a machine the endpoint serves; the us-east-2 instance gets HTTP 451.

A file the archive does not publish is reported as `missing (404)` and the run carries on; the command exits 1 at the end if any were missing.

## Stage 1: Parquet, the 1-second table and the quality report

With `--s3` each step reads its inputs from the bucket, uploads its outputs and removes local copies. A month that is already built is skipped, so a stopped run can be started again. Convert metrics before trades: the trades step reads them for open interest.

```
uv run slc build-parquet --dataset klines  --start 2021-01-01 --end 2026-11-30 --s3
uv run slc build-parquet --dataset metrics --start 2022-01-01 --end 2026-11-30 --s3
uv run slc build-parquet --dataset trades  --start 2022-01-01 --end 2026-11-30 --s3
uv run slc build-levels --s3
uv run slc build-manifest --s3
uv run slc quality-report --start 2022-01-01 --end 2026-11-30 --s3
```

Add `--market cm --start 2023-06-25 --end 2024-10-14` for the coin-margined validation contracts (metrics and trades only).

## Stage 2: the event study

Development period only; the commands refuse to read past 31 May 2026.

```
uv run slc detect-events --s3     # event table and control candidates, per asset-month
uv run slc validate-proxy --s3    # liquidation proxy against coin-margined snapshots
uv run slc event-study --s3       # controls, RQ1, RQ4, fixed-rule trade, reports/stage2/
uv run slc build-manifest --s3
```

## Stage 3: the backtester

```
uv run slc backtest --s3          # the fixed rule on the trade tape, every cost setting and flaw
uv run slc backtest-report --s3   # reports/stage3/
uv run python scripts/survivorship_universe.py   # prints the C6 universe; copied by hand into configs/assets.yaml
```
