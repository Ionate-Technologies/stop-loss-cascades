# Data

All data is free and comes from Binance USD-M futures. Cascades play out in seconds to minutes, so the event study and backtests run on trade-level data. Candles are used only to build levels. Sources: the [Binance public data repository](https://github.com/binance/binance-public-data) and the [public data site](https://data.binance.vision).

## Sources

| Dataset | Source | Coverage used | Use |
| --- | --- | --- | --- |
| aggTrades | data.binance.vision, futures/um daily and monthly files | Jan 2022 - Nov 2026 | Event detection, realised moves, fills, slippage calibration, liquidation proxy |
| klines (1m) | data.binance.vision | Jan 2021 - Nov 2026 (one extra year to seed 52-week levels) | Level construction |
| metrics | data.binance.vision, futures/um/daily/metrics | Jan 2022 - Nov 2026 | Open interest and long/short ratios |
| Funding rate | Binance REST fundingRate endpoint | Jan 2022 - Nov 2026 | Funding cost in the hardened backtester; feature |
| liquidationSnapshot | data.binance.vision, futures/um/daily/liquidationSnapshot | Jan 2022 - Mar 2024 (archive ends 31 Mar 2024) | Validation of the liquidation proxy only |
| Listing dates | Binance exchangeInfo + archive file listing | Full window | Asset availability checks |

Assets: BTCUSDT, ETHUSDT, SOLUSDT and AVAXUSDT perpetuals. All four traded throughout the window, so no survivorship filtering is needed for the main set. Survivorship is still tested as a planted flaw on a supplementary universe (see [decisions.md](decisions.md)).

Open-interest and long/short-ratio data comes from the `metrics` files; their frequency is discussed in [binance-public-data issue #211](https://github.com/binance/binance-public-data/issues/211).

## Splits

| Split | Period | Use |
| --- | --- | --- |
| Seed | Jan - Dec 2021, klines only | Initialises the 52-week levels |
| Development | 1 Jan 2022 - 31 May 2026 | All exploration, tuning and walk-forward evaluation |
| Locked holdout | 1 Jun - 30 Nov 2026 | Evaluated once in Stage 6, after every configuration is frozen |

## The 31 March 2024 liquidationSnapshot cutoff

The free liquidationSnapshot archive ends on 31 March 2024 (see [binance-public-data issue #337](https://github.com/binance/binance-public-data/issues/337)). Snapshots are therefore used only to validate the liquidation proxy over Jan 2022 - Mar 2024. They are never a model input, and nothing after March 2024 depends on them.

The proxy is built from trades and open interest for the whole window. It is the peak 1-second aggressive-volume z-score in the 60 seconds after the break, counted only when open interest fell over the 5-minute interval containing the break. Because the snapshot feed is sampled, validation uses Spearman rank correlation between the proxy and snapshot totals over 5-minute windows.

- If rho >= 0.5, H2 uses the proxy.
- If rho < 0.5, H2 uses the open-interest drop alone, and the write-up states that limitation.

The result is settled in Stage 2 (TODO(Stage 2): report rho and the chosen H2 input).

## No L2 order book

No order-book history is used, because none is available for free. Slippage is modelled from the aggTrades tape (tape-walk fill plus a square-root impact term). See `configs/costs.yaml`.

## Storage layout

Working storage is a private S3 bucket named by `SLC_S3_BUCKET`.

| Location | Contents |
| --- | --- |
| `s3://$SLC_S3_BUCKET/stop-loss-cascades/raw/` | Raw zip files exactly as downloaded, with Binance's checksums verified |
| `s3://$SLC_S3_BUCKET/stop-loss-cascades/` (other prefixes) | Parquet partitioned by symbol/date, timestamps in UTC milliseconds; event table, level table and run outputs |

Each versioned table has a manifest recording its file hash, row count and build commit.

## Downloading

`slc download` fetches daily archive files into raw storage, mirroring the archive's own folder layout, and checks each zip against the sha256 Binance publishes beside it. Raw files are never edited: a file that fails its checksum is deleted and fetched again. aggTrades and klines are taken as monthly files; metrics and liquidationSnapshot exist as daily files only. With `--to-s3`, verified files go straight to the raw prefix of the private bucket. Funding history comes from the public `fundingRate` endpoint, which needs no API key. See [scripts/README.md](../scripts/README.md) for the commands.

## Data-quality checks

Planned for Stage 1 and summarised in a committed report. Any day failing a check is listed and excluded.

- Gaps in the trade stream longer than 60 seconds
- Duplicate trade IDs
- Prices more than 20% from the 1-minute median
- Missing days
- Checksum verification of every raw file

## Redistribution policy

Raw Binance files are never republished, in the repository or in the released dataset. The repository ships scripts that rebuild them from the public sources. At release, the event table, level table, results and run registry are published to a Hugging Face dataset under CC BY 4.0 (see `LICENSE-DATA`).
