# Scripts

`slc.py` runs the stage commands: `uv run python scripts/slc.py --help`, or `uv run slc --help`.

| Command | Stage | Purpose |
| --- | --- | --- |
| `download` | 0-1 | Download Binance public data with checksum verification |
| `build-levels` | 1 | Build the level table |
| `detect-events` | 2 | Detect break events and draw matched controls |
| `validate-proxy` | 2 | Validate the liquidation proxy against snapshots |
| `backtest` | 3 | Run the naive, hardened or single-flaw backtester |
| `train-classifier` | 4 | Train the cascade-vs-reversal classifier |
| `train-rl` | 5 | Train a PPO policy |
| `evaluate` | 5 | Evaluate policies and compute the exploit gap |
| `holdout` | 6 | Run the locked holdout once (needs `--confirm-frozen` and a clean git tree) |
| `report` | 7 | Build report tables and plots |

`download` works for single days and date ranges. Every other command is currently a stub that raises `NotImplementedError`.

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
