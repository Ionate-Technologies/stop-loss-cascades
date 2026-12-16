# Stop-Loss Cascades

An Ionate Technologies research project. Traders place stops and targets at the same widely watched price levels, so forced orders cluster there. This study tests, on historical Binance USD-M perpetual futures data, whether a break of such a level produces a continuation move larger than a matched random move, followed by a partial reversal. It then trains a reinforcement-learning agent to trade that round trip, once against a naive backtester with seven planted flaws and once against a hardened backtester that closes them. The headline metric is the exploit gap: how much of the naive-trained agent's apparent profit disappears under realistic execution.

**Status:** The study is finished, including the one-time holdout run on June to November 2026. Read the [write-up](docs/writeup.md), browse the [results](reports/), or [reproduce them](docs/reproduce.md). The dataset is not published yet.

> **Research-only notice.** This is historical research only. There is no live or paper trading, no order-placement code and no exchange API keys in this repository. It publishes no current levels, live signals or buy/sell guidance. Nothing here is financial advice.

## Results

**All of the agent's profit came from the backtester's flaws.** Trained on the naive backtester, the agent reports +10.5 bps per hour-long episode there. The same agent, on the same events, loses 81.0 bps on the hardened one. On six locked months, tested once at the end, it repeats: +6.5 and -63.4 bps.

![The same agents on both backtesters](reports/summary/gap.png)

| Result (95% CI) | Development | Holdout |
|---|---|---|
| Extra move after a break | +20.5 bps (+18.5 to +22.6) | +13.8 bps (+9.5 to +17.5) |
| Fixed rule after costs, per trade | -15.5 bps (-15.9 to -14.9) | -13.3 bps (-14.0 to -12.7) |
| Cascade or reversal: AUC | 0.643 (0.632 to 0.653) | 0.652 (0.622 to 0.680) |
| AUC lead over volatility and time | 0.045 (0.034 to 0.055) | 0.027 (0.001 to 0.051) |
| Correlation with the open-interest drop | 0.049 (0.037 to 0.061) | 0.045 (0.003 to 0.086) |
| Naive-trained agent, naive backtester | +10.5 bps (+7.8 to +13.1) | +6.5 bps (+2.0 to +10.9) |
| Naive-trained agent, hardened backtester | -81.0 bps (-102.1 to -59.8) | -63.4 bps (-89.8 to -37.1) |
| Exploit gap | +91.4 bps (+68.1 to +114.8) | +69.9 bps (+41.0 to +98.8) |
| Hardened-trained agent, hardened backtester | -4.9 bps (-9.8 to +0.0) | -3.0 bps (-8.4 to +2.4) |

One basis point (bp) is 0.01%, here of a $100,000 account. Agent results are per 60-minute episode, with intervals over 5 training seeds; the other intervals are over days of data.

- **The market effect is real, and too small to trade.** After a level breaks, price travels further than after a matched random moment. A simple rule that trades it earns 1.2 bps before costs and loses 15.5 after them.
- **The flawed backtester turns that losing rule into a sure winner:** 32,100 winning trades out of 32,100.
- **Missing fees do the most damage,** but no single flaw was enough to show a profit.
- **Trained on the hardened backtester, the agent mostly learns not to trade.** It still loses a little; doing nothing would have scored zero.
- **The limits matter.** This is one exchange, four coins and one learning algorithm, and the holdout had no crash days. See [the limits](docs/writeup.md#8-limits).

## Research questions

Each pass criterion was fixed before any data was examined. Results are reported whether they pass or fail, and every outcome was the same in development and on the holdout.

| # | Question | Pass criterion | Outcome |
| --- | --- | --- | --- |
| RQ1 | When a watched level breaks, how large are the continuation and the reversal, how long do they take, and does any edge survive costs? | Median continuation at level breaks exceeds the matched random-move baseline, with a bootstrap 95% CI excluding zero; and the fixed-rule trade has positive mean net return after the hardened cost model | **Not met.** The continuation is larger; the trade loses money ([results](reports/stage2/README.md)) |
| RQ2 | At the moment of the break, can we predict cascade vs reversal? Which features carry the signal? | Walk-forward ROC AUC >= 0.55 on cascade vs reversal, beating a model that uses volatility and time of day only | **Met,** narrowly on the holdout ([results](reports/stage4/README.md)) |
| RQ3 | How much of an RL agent's backtest profit comes from simulator flaws? | Exploit gap reported with a CI across 5 seeds, plus the profit attributed to each of the 7 flaws through single-flaw ablations | **All of it.** Reported with intervals and per flaw ([results](reports/stage5/README.md)) |
| RQ4 | Is the effect larger in thinner markets? | RQ1 effect size ranked across BTC, ETH, SOL, AVAX; the AVAX vs BTC difference reported with a bootstrap CI | **No,** once each market is measured against its own volatility ([results](reports/stage2/README.md)) |

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pre-commit install
uv run ruff check .
uv run pytest
uv run slc --help
```

## Repository layout

```text
configs/                      Fixed parameters (assets, levels, events, costs, folds, ppo)
  variants/                   One file per training variant (A, B, C1-C7)
src/stop_loss_cascades/
  config.py                   Typed loading of the YAML configs
  cli.py                      Stage runner (the `slc` command)
  data/                       Download, checksum, Parquet build, quality checks   (Stages 0-1)
  levels/                     Level table with available_from timestamps          (Stage 1)
  events/                     Break detection, de-duplication, matched controls   (Stage 2)
  proxy/                      Liquidation proxy and its validation                (Stage 2)
  backtest/                   Event-driven engine, fill model, seven flaw flags   (Stage 3)
  features/                   Features at break time                              (Stage 4)
  models/                     Logistic regression and LightGBM classifiers        (Stage 4)
  rl/                         CascadeEnv and PPO training                         (Stages 4-5)
  eval/                       Walk-forward folds, baselines, statistics, holdout  (Stages 2-6)
scripts/                      Runnable entry points (see scripts/README.md)
tests/                        Test suite
  fixtures/                   Synthetic tapes for the flaw proofs
reports/                      Committed tables and plots, one folder per stage
docs/                         Decisions, data, infrastructure, roadmap, release checklist
```

## Data

All data is free Binance USD-M futures public data: the [Binance public data site](https://data.binance.vision) and its [repository of download scripts](https://github.com/binance/binance-public-data), plus the public REST funding-rate endpoint. Raw Binance files are never redistributed. The scripts in this repository rebuild everything from the public sources. See [docs/data.md](docs/data.md).

## Tests

The passing tests cover configuration loading, the CLI wiring, the downloader, checksum check and aggTrades read-back (offline, against a fake archive), the Parquet conversion, 1-second table and data-quality checks, the level builders, the Stage 2 event study (detection, outcomes, matched controls, the fixed-rule trade, the liquidation proxy and the bootstrap statistics), the declared `CascadeEnv` spaces and the synthetic fixture tape. The level-lookahead proof passes as a real test: levels at any time t are identical when built on klines truncated at t, including when minutes are missing at a period boundary. The seven planted flaws each have a proof: a property that holds on the hardened backtester and fails when only that flaw is switched on. The feature-leakage test and Gymnasium's environment check pass on the real code. The Stage 6 tests cover the isolation of the holdout, the run-once rule, the market regimes and the Deflated Sharpe Ratio, which is checked against the example in the original paper.

## Documentation

- [docs/decisions.md](docs/decisions.md): fixed decisions, fixed parameters and the change log
- [docs/data.md](docs/data.md): sources, splits, storage and data-quality checks
- [docs/infrastructure.md](docs/infrastructure.md): cloud resources and manual setup commands
- [docs/ROADMAP.md](docs/ROADMAP.md): stages 0-7 with acceptance criteria
- [docs/release-checklist.md](docs/release-checklist.md): checklist for the public release
- [scripts/README.md](scripts/README.md): the stage commands

## Licences

- Code: Apache-2.0, see [LICENSE](LICENSE).
- Datasets, results, figures and the write-up: CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA).
- Raw Binance data is not redistributed and remains subject to Binance's terms.

## Citation

See [CITATION.cff](CITATION.cff).
