---
license: cc-by-4.0
pretty_name: Stop-Loss Cascades
language:
  - en
tags:
  - finance
  - market-microstructure
  - backtesting
  - reinforcement-learning
  - reward-hacking
  - tabular
size_categories:
  - 100K<n<1M
configs:
  - config_name: events
    data_files: data/events.parquet
    default: true
  - config_name: controls
    data_files: data/controls.parquet
  - config_name: levels
    data_files: data/levels.parquet
  - config_name: rule_trades
    data_files: data/rule_trades.parquet
  - config_name: predictions
    data_files: data/predictions.parquet
  - config_name: policy_episodes
    data_files: data/policy_episodes.parquet
  - config_name: runs
    data_files: data/runs.parquet
  - config_name: manifest
    data_files: data/manifest.parquet
---

# Stop-Loss Cascades

The derived data behind [How a backtester manufactures alpha](https://github.com/Ionate-Technologies/stop-loss-cascades/blob/main/docs/writeup.md): 35,930 breaks of widely watched price levels in four crypto perpetual futures, what happened after each, and what 74 reinforcement-learning agents did with them. Code: [Ionate-Technologies/stop-loss-cascades](https://github.com/Ionate-Technologies/stop-loss-cascades).

> Historical research only. There is no live or paper trading in this project and no order-placement code. It publishes no current levels, live signals or buy/sell guidance. Nothing here is financial advice.

**The main finding.** An agent trained on a backtester with seven common flaws reports a profit of 10.5 basis points (bps) per hour-long episode. The same agent loses 81.0 bps on a realistic backtester. On six locked months the two numbers are +6.5 and -63.4.

## Tables

BTCUSDT, ETHUSDT, SOLUSDT and AVAXUSDT perpetuals on Binance, unless noted. `period` is `development` (January 2022 to May 2026) or `holdout` (June to November 2026, evaluated once). Columns ending in `_ms` are UTC milliseconds. Results in bps are of a $100,000 account.

| Table | Rows | One row is |
|---|---|---|
| `events` | 35,930 | A level break and what price did after it |
| `controls` | 172,193 | A matched moment with no level nearby, up to five per event |
| `levels` | 48,604 | A price level, when it became known and when it expired |
| `rule_trades` | 431,160 | One trade of the fixed rule under one cost setting or flaw |
| `predictions` | 22,962 | Cascade probabilities for an event the models were not trained on |
| `policy_episodes` | 528,698 | One agent playing one event on one backtester |
| `runs` | 94 | A training run: its settings, seed, fold and code version |
| `manifest` | 65,332 | A processed file of the study: its hash, row count and code version |

`results/` holds the CSV tables behind every number in the write-up.

### Main columns

**`events`**
- `direction`: `down` or `up`. `level_price`, `level_types`: the level broken; nearby levels are merged and all their types listed.
- `sigma_bps`: volatility of the hour before, scaled to one hour.
- `c_entry_bps_60`: how far price travelled in the direction of the break within 60 minutes, at its furthest, from the break price. `c_bps_60` counts from the level. Also for 5, 15 and 240 minutes.
- `retracement_60`: the share of that move given back by the end of the window.
- `label`: `cascade`, `reversal` or `ambiguous`.
- `oi_change`: change in open interest over the 5 minutes containing the break. `flow_z_peak`: peak one-second volume in the following minute, as a z-score.

**`controls`**: `event_id` is the event matched. The other columns have the same meaning as in `events`.

**`rule_trades`**: `scenario` is `hardened` (realistic), a cost sensitivity such as `fee_x2`, one flaw such as `fill_at_touch`, or `naive` (all flaws). Every event has a trade here; the study then keeps one position at a time per coin, so its plain averages differ from the published ones (-17.6 against -15.5 bps for `hardened` in development).

**`predictions`**: `lightgbm`, `logistic` and `vol_time` are probabilities of a cascade. `fold` is the test fold, 5 being the holdout.

**`policy_episodes`**
- `variant`: `A` was trained on the naive backtester, `B` on the hardened one, `C1` to `C7` with one flaw each, `B20` hardened on 20 coins. `C6` and `B20` were trained and tested on a wider set of coins.
- The 20 tuning runs in `runs` have no episodes here; their results are in `results/stage5/tuning.csv`.
- `mode`: the backtester it played on: `hardened`, `naive`, `flawed` (its own flaw), or `repaired_...` (naive with one flaw fixed).
- `net_bps`, `gross_bps`, `fee_bps`, `impact_bps`, `funding_bps`: the result and where it went.
- `action_0` to `action_8`: steps spent on each action. 0 is flat; 1 to 4 are short 50%, short 100%, long 50% and long 100%; 5 to 8 are the same with a stop and target.

## Example: the exploit gap

```python
import polars as pl

episodes = pl.read_parquet("data/policy_episodes.parquet")
print(
    episodes.filter(pl.col("variant") == "A", pl.col("mode").is_in(["naive", "hardened"]))
    .group_by("period", "mode")
    .agg(pl.col("net_bps").mean().round(1))
    .sort("period", "mode")
)
# development: hardened -81.0, naive 10.5
# holdout:     hardened -63.4, naive 6.5
```

## How it was made

Everything is computed from the trades, 1-minute candles, open interest and funding in [Binance's public archive](https://data.binance.vision). **None of those raw files are included**, and they stay under Binance's own terms. The code repository downloads them from the source and rebuilds these tables; see its [reproduction guide](https://github.com/Ionate-Technologies/stop-loss-cascades/blob/main/docs/reproduce.md).

## Limits

- One exchange, four main coins, one kind of event, one learning algorithm.
- The hardened backtester is a model too. Without order-book history, slippage is estimated from trades.
- Levels still active when the data ends on 30 November 2026 are left out, so that the table holds no current ones. Round numbers are kept: they are a fixed grid.
- No day in the holdout counts as a crash under the study's definition.
- `liquidation_proxy` in `events` failed its check against real liquidation data and should not be used as a measure of liquidations.

The write-up's [limits section](https://github.com/Ionate-Technologies/stop-loss-cascades/blob/main/docs/writeup.md#8-limits) has the rest.

## Licence and citation

CC BY 4.0. Please cite:

> Devaansh Pathak (2026). How a backtester manufactures alpha: a case study on stop-loss cascades in crypto perpetuals. Ionate Technologies. https://github.com/Ionate-Technologies/stop-loss-cascades
