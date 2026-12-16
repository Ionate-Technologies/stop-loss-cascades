# Data

All data is free and comes from Binance USD-M futures. Cascades play out in seconds to minutes, so the event study and backtests run on trade-level data. Candles are used only to build levels. Sources: the [Binance public data repository](https://github.com/binance/binance-public-data) and the [public data site](https://data.binance.vision).

## Sources

| Dataset | Source | Coverage used | Use |
| --- | --- | --- | --- |
| aggTrades | data.binance.vision, futures/um daily and monthly files | Jan 2022 - Nov 2026 | Event detection, realised moves, fills, slippage calibration, liquidation proxy |
| klines (1m) | data.binance.vision | Jan 2021 - Nov 2026 (one extra year to seed 52-week levels) | Level construction |
| metrics | data.binance.vision, futures/um/daily/metrics | Jan 2022 - Nov 2026 | Open interest and long/short ratios |
| Funding rate | Binance REST fundingRate endpoint | Jan 2022 - Nov 2026 | Funding cost in the hardened backtester; feature |
| liquidationSnapshot | data.binance.vision, futures/cm/daily/liquidationSnapshot (coin-margined contracts only) | 25 Jun 2023 - 14 Oct 2024 (everything the archive holds) | Validation of the liquidation proxy only |
| Coin-margined aggTrades and metrics | data.binance.vision, futures/cm | 25 Jun 2023 - 14 Oct 2024 | Building the proxy on the validation contracts only |
| Listing dates | Binance exchangeInfo + archive file listing | Full window | Asset availability checks |

Assets: BTCUSDT, ETHUSDT, SOLUSDT and AVAXUSDT perpetuals. All four traded throughout the window, so no survivorship filtering is needed for the main set. Survivorship is still tested as a planted flaw on a supplementary universe (see [decisions.md](decisions.md)).

Open-interest and long/short-ratio data comes from the `metrics` files; their frequency is discussed in [binance-public-data issue #211](https://github.com/binance/binance-public-data/issues/211).

## Splits

| Split | Period | Use |
| --- | --- | --- |
| Seed | Jan - Dec 2021, klines only | Initialises the 52-week levels |
| Development | 1 Jan 2022 - 31 May 2026 | All exploration, tuning and walk-forward evaluation |
| Locked holdout | 1 Jun - 30 Nov 2026 | Evaluated once in Stage 6, after every configuration is frozen |

## Supplementary universe for the survivorship ablation

The C6 ablation uses the 20 perpetuals in `configs/assets.yaml` (`survivorship_universe`). The 16 outside the main set were downloaded and converted on 16 Dec 2026: trades, open interest and funding from 1 Jan 2022 to 31 May 2026, klines from 2021. A delisted contract stops on its last trading day. Nothing from the holdout period was downloaded.

- Every archive file passed its checksum. Three daily metrics files do not exist in the archive: SANDUSDT 8 and 13 Dec 2023, NEARUSDT 18 Dec 2023.
- 22,089 asset-days. 119 have no trades in the archive, nearly all on eight dates between 28 Aug and 14 Nov 2022 that the main four assets miss too.
- Four asset-days hold prices more than 20% from their minute's median: LUNAUSDT on 11 and 12 May 2022 (its collapse), and CRVUSDT and DOTUSDT on 10 Oct 2025 (the crash for which AVAXUSDT was kept).
- With the 60-second gap rule 5,811 asset-days (26%) would be excluded, up to 80% for CHRUSDT, because these contracts trade thinly. The rule is therefore off for this set, and four real crash days are kept (see [decisions](decisions.md), 16 Dec 2026). That leaves the 119 days without trades excluded.
- 118,852 break events over the 20 coins, from 2,311 (LUNAUSDT, listed until May 2022) to 10,033 (BNBUSDT). Round-number steps follow the rule in [decisions](decisions.md), 16 Dec 2026.

## Liquidation snapshots: coin-margined only

The public archive holds no liquidationSnapshot files for USD-M futures: `futures/um/daily/liquidationSnapshot/` is empty for every symbol (checked 15 Dec 2026). Snapshots are published only for coin-margined contracts, from 25 June 2023 to 14 October 2024.

The liquidation proxy is therefore validated on the coin-margined perpetual matching each study asset: BTCUSD_PERP, ETHUSD_PERP, SOLUSD_PERP and AVAXUSD_PERP. The same proxy is built from each contract's own trades and open interest and compared with that contract's snapshots over the whole available period. Snapshots are never a model input, and nothing in the main study depends on them.

This rests on one assumption, which the write-up states: a proxy that tracks forced flow on the coin-margined perpetual of an asset also tracks it on the USD-M perpetual of the same asset. The two are different contracts with different margin currencies, traders and liquidity, so the validation is indirect evidence, not a direct test.

The proxy is built from trades and open interest for the whole window. It is the peak 1-second aggressive-volume z-score in the 60 seconds after the break, counted only when open interest fell over the 5-minute interval containing the break. Because the snapshot feed is sampled, validation uses Spearman rank correlation between the proxy and snapshot totals over 5-minute windows.

- If rho >= 0.5, H2 uses the proxy.
- If rho < 0.5, H2 uses the open-interest drop alone, and the write-up states that limitation.

Stage 2 result: rho is 0.07, so H2 uses the open-interest drop alone. That measure tracks liquidations even less (0.01 to 0.03). The peak volume z-score without the open-interest condition (0.12 to 0.25) is reported beside it as a secondary, exploratory measure that does not decide H2.

## No L2 order book

No order-book history is used, because none is available for free. Slippage is modelled from the aggTrades tape (tape-walk fill plus a square-root impact term). See `configs/costs.yaml`.

## Storage layout

Working storage is a private S3 bucket named by `SLC_S3_BUCKET`.

| Location | Contents |
| --- | --- |
| `s3://$SLC_S3_BUCKET/stop-loss-cascades/raw/` | Raw zip files exactly as downloaded, with Binance's checksums verified |
| `.../processed/<market>/trades/symbol=<s>/date=<d>/` | aggTrades as Parquet, one file per UTC day, timestamps in UTC milliseconds |
| `.../processed/<market>/one_second/symbol=<s>/date=<d>/` | 1-second table: 86,400 rows a day with aggressive buy and sell volume, last price, open interest and funding |
| `.../processed/<market>/klines/symbol=<s>/month=<m>/` and `.../metrics/...` | 1m klines and 5-minute metrics, one small file per month |
| `.../processed/_quality/` | Per-day results of the data-quality checks |
| `.../processed/manifest.parquet` | File hash, row count and build commit of every processed file |

`<market>` is `um` for the study assets and `cm` for the coin-margined validation contracts.

### The 1-second table

Every second of every day has a row. A second with no trade has zero volume and carries the last traded price forward. Aggressive buy volume is the quantity of trades where the buyer was the taker; aggressive sell volume the converse. Each second also carries its highest and lowest trade price, its trade count, and the notional of aggressive buys and of aggressive sells, which gives each side's average price for the second.

Open interest and funding are joined backwards in time only. A second sees the latest 5-minute open-interest reading and the latest settled funding rate stamped at or before it, never a later one. An open-interest reading more than 15 minutes old is not carried forward and is left empty.

## Downloading

`slc download` fetches daily archive files into raw storage, mirroring the archive's own folder layout, and checks each zip against the sha256 Binance publishes beside it. Raw files are never edited: a file that fails its checksum is deleted and fetched again. aggTrades and klines are taken as monthly files; metrics and liquidationSnapshot exist as daily files only. With `--to-s3`, verified files go straight to the raw prefix of the private bucket. Funding history comes from the public `fundingRate` endpoint, which needs no API key. That endpoint answers HTTP 451 to the EC2 instance in us-east-2, so funding is fetched from a machine outside the restricted region and uploaded with the same command. See [scripts/README.md](../scripts/README.md) for the commands.

## What was downloaded

The full window was downloaded on 15 Dec 2026. Every zip matched its published sha256.

| Dataset | Files | Size | Missing from the archive |
| --- | --- | --- | --- |
| USD-M aggTrades, monthly, Jan 2022 - Nov 2026 | 236 (59 per asset) | 83.8 GB | None |
| USD-M klines 1m, monthly, Jan 2021 - Nov 2026 | 284 (71 per asset) | 0.49 GB | None |
| USD-M metrics, daily, Jan 2022 - Nov 2026 | 7,180 (1,795 per asset) | 83 MB | None |
| USD-M funding, Jan 2022 - Nov 2026 | 4 (5,385 rows each; SOLUSDT 5,460) | 0.2 MB | None |
| Coin-margined aggTrades, monthly, Jun 2023 - Oct 2024 | 68 (17 per contract) | 3.7 GB | None |
| Coin-margined liquidationSnapshot, daily | 1,802 | 2.8 MB | 110 days with no file |
| Coin-margined metrics, daily | 1,516 | 10 MB | 396 days with no file |

Two gaps affect the proxy validation only:

- **Coin-margined metrics** are absent for all four contracts from early March to early June 2024 (97 to 101 days each), plus a few single days. The proxy needs open interest, so those days drop out of the validation.
- **Coin-margined snapshots** have no file on scattered days: 6 for BTCUSD_PERP, 4 for ETHUSD_PERP, 23 for SOLUSD_PERP and 77 for AVAXUSD_PERP. TODO(Stage 2): decide whether a day with no file means no liquidations or no data, and state the choice.

## Data-quality checks

Run per symbol and UTC day while the trades are converted, and summarised in a committed report under `reports/stage1/`. Any day failing a check is listed and excluded.

- Gaps in the trade stream longer than 60 seconds
- Duplicate trade IDs
- Prices more than 20% from the 1-minute median
- Missing days
- Checksum verification of every raw file

### Results (built 15 Dec 2026)

The processed data holds 6.34 billion USD-M trades and 19,038 files, all listed in `processed/manifest.parquet`. The full reports are [reports/stage1/data_quality.md](../reports/stage1/data_quality.md) and [reports/stage1/data_quality_coin_margined.md](../reports/stage1/data_quality_coin_margined.md), each with a CSV of excluded days.

| Asset | Days | Excluded | Missing | With gaps | With duplicate IDs | Repaired | Kept by exception |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BTCUSDT | 1,795 | 21 | 8 | 13 | 0 | 2 | 0 |
| ETHUSDT | 1,795 | 19 | 7 | 12 | 0 | 3 | 0 |
| SOLUSDT | 1,795 | 21 | 7 | 13 | 1 | 3 | 0 |
| AVAXUSDT | 1,795 | 66 | 7 | 59 | 0 | 2 | 1 |

In all, 127 of 7,180 asset-days (1.8%) are excluded. What lies behind the numbers:

- **Archive holes.** Eight days between 28 Aug and 14 Nov 2022 have no trades in the monthly files, for all or most assets, and the days next to them carry the matching gap.
- **Repeated rows, repaired.** The archive repeats large blocks of trades on 11-13 Sep 2022 for every asset. 19.6 million repeated rows were removed, keeping the first copy of each, and all ten affected asset-days then pass every check.
- **One conflicting ID.** SOLUSDT on 16 Jul 2025 has two different trades under one ID. That cannot be repaired, so the day stays excluded.
- **Market-wide pauses.** Seven further days have a gap over 60 seconds on all four assets at once.
- **Quiet minutes on AVAXUSDT.** 47 of its gap days are gaps no other asset shares: the contract simply went more than 60 seconds without a trade.
- **A real crash, kept.** AVAXUSDT on 10 Oct 2025 has 1,961 trades more than 20% from their minute's median. This is price action, not bad data, so the day is kept by a named exception in `configs/assets.yaml`.
- **SOLUSDT klines** are missing for 26-28 Feb and 1-2 Apr 2022, so no previous-day level is built from those days.

The coin-margined validation contracts trade far less: 26% to 93% of their days have a gap over 60 seconds. The gap rule is therefore not applied to them, and none of their 1,912 contract-days is excluded.

## Redistribution policy

Raw Binance files are never republished, in the repository or in the released dataset. The repository ships scripts that rebuild them from the public sources. At release, the event table, level table, results and run registry are published to a Hugging Face dataset under CC BY 4.0 (see `LICENSE-DATA`).
