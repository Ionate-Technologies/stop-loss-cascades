# Reproduce the results

From Binance's public download to every number in the [write-up](writeup.md). No exchange account or API key is needed.

Each step was run as part of the study, mostly with `--s3`. The whole sequence has not yet been run from a fresh clone.

## What you need

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- About 85 GB for the raw trades of the four main coins, and more for the converted files. The agents' episode caches take 31 GB (four coins) and 47 GB (20 coins).
- For the agents, a machine with many cores and 64 GB of memory. No GPU. On 16 virtual cores the 64 training runs took two and a half hours and the 20 tuning runs about 50 minutes.

```sh
uv sync
uv run pytest
```

Everything is read and written under `data/` and `runs/`, which git ignores. To work from a private S3 bucket instead, set `SLC_S3_BUCKET`, add `--to-s3` to the downloads and `--s3` to the other commands.

## 1. Data

```sh
uv run slc download --dataset aggTrades --frequency monthly --start 2022-01-01 --end 2026-11-30
uv run slc download --dataset klines    --frequency monthly --start 2021-01-01 --end 2026-11-30
uv run slc download --dataset metrics     --start 2022-01-01 --end 2026-11-30
uv run slc download --dataset fundingRate --start 2022-01-01 --end 2026-11-30

uv run slc build-parquet --dataset klines  --start 2021-01-01 --end 2026-11-30
uv run slc build-parquet --dataset metrics --start 2022-01-01 --end 2026-11-30
uv run slc build-parquet --dataset trades  --start 2022-01-01 --end 2026-11-30
uv run slc build-levels
uv run slc quality-report --start 2022-01-01 --end 2026-11-30
```

Every file is checked against the checksum Binance publishes. Funding comes from a public endpoint that some regions cannot reach, the United States among them.

The check of the liquidation proxy needs the coin-margined contracts as well:

```sh
uv run slc download --market cm --dataset liquidationSnapshot --start 2023-06-25 --end 2024-10-14
uv run slc download --market cm --dataset metrics --start 2023-06-25 --end 2024-10-14
uv run slc download --market cm --dataset aggTrades --frequency monthly --start 2023-06-25 --end 2024-10-14
uv run slc build-parquet --market cm --dataset metrics --start 2023-06-25 --end 2024-10-14
uv run slc build-parquet --market cm --dataset trades  --start 2023-06-25 --end 2024-10-14
```

Some of these files do not exist in the archive ([data.md](data.md) lists them). The download reports them and exits with code 1; that is expected.

## 2. The effect and the fixed rule

```sh
uv run slc detect-events
uv run slc validate-proxy
uv run slc event-study        # reports/stage2/
uv run slc backtest
uv run slc backtest-report    # reports/stage3/
```

## 3. Prediction

```sh
uv run slc build-episodes
uv run slc cache-episodes
uv run slc predictability-report                                       # reports/stage4/
uv run python scripts/predictability_checks.py data/episode_cache      # exploratory checks
```

## 4. The agents

The survivorship runs use 16 more coins, listed under `survivorship_universe` in `configs/assets.yaml`. Run the download and build steps of section 1 for each with `--symbol`, up to 2026-05-31, then `detect-events` and `build-episodes` with `--symbol`. Then:

```sh
uv run slc cache-episodes --universe --out data/universe_cache
uv run slc tune-rl --workers 16
uv run slc train-rl --workers 16
uv run slc evaluate --workers 16
uv run slc exploit-report                                              # reports/stage5/
uv run python scripts/exploit_checks.py                                # exploratory checks
```

## 5. The holdout

```sh
uv run slc train-rl --final --workers 16
uv run slc holdout --rehearse --workers 16            # on known months first
uv run slc holdout --confirm-frozen --workers 16      # reports/holdout/
uv run slc robustness --workers 16                    # reports/robustness/
```

The holdout command refuses to run twice in the same work folder. Ours was run once, at the tag `v0.9.0-rc1`.

## 6. The write-up's table and figures

```sh
uv run slc report             # reports/summary/, from the committed results only
```

This step needs no data. A test checks that the headline table in the write-up is the one this command builds.

## How close to expect

The data steps, the event study, the backtests and the classifiers use fixed seeds and should give the same numbers. Training also uses fixed seeds, but PPO can differ slightly between processors and library versions, so expect the agents' results to agree within their intervals and not digit for digit.
