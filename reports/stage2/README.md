# Stage 2: event study

Development period only, 2022-01-01 to 2026-05-31. The locked holdout was not read. Nothing here is a trading recommendation.

## RQ1: does a level break continue further than a matched random move?

Pass criterion, set before any data was examined: the median continuation at level breaks exceeds the matched baseline with a bootstrap 95% CI excluding zero, and the fixed-rule trade has a positive mean net return after the hardened cost model.

- **Continuation, 60-minute horizon, all assets pooled:** events 63.32 bps against controls 42.83 bps. Difference 20.50 bps, 95% CI 18.52 to 22.57 (32,189 events, 159,761 controls). Above zero.
- **Fixed-rule trade after costs:** mean net -16.40 bps per trade, 95% CI -16.84 to -15.91 (27,519 trades). Not positive.
- **RQ1 pass criterion: not met.**

Both sides of the comparison are measured from the price at the moment itself (the break threshold for an event, the last price for a control), so neither starts ahead. The plan's own measure, from the level, is 5 bps larger for every event by construction and is reported in `horizons.csv`.

| Asset | Events | Controls | Event median (bps) | Control median (bps) | Difference | 95% CI | Difference (sigma) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AVAXUSDT | 9,586 | 47,529 | 83.63 | 54.51 | 29.12 | 25.48 to 32.63 | 0.271 |
| BTCUSDT | 9,670 | 47,880 | 44.74 | 30.36 | 14.37 | 11.96 to 16.51 | 0.276 |
| ETHUSDT | 7,367 | 36,598 | 61.91 | 40.23 | 21.68 | 19.18 to 24.18 | 0.296 |
| SOLUSDT | 5,566 | 27,754 | 78.62 | 56.64 | 21.98 | 18.81 to 26.04 | 0.266 |

Across the asset x level type x direction grid, 36 of 40 cells differ from their controls after the Benjamini-Hochberg correction at 10%: 36 with a larger continuation than controls and 0 with a smaller one. The full grid is in `rq1.csv`.

![Events against controls](rq1_events_vs_controls.png)

### Size, timing and reversal

| Horizon | Event median from level (bps) | Median time to extreme (min) | Median retracement, events | Median retracement, controls |
| --- | --- | --- | --- | --- |
| 5 min | 31.66 | 1.5 | 0.76 | 1.13 |
| 15 min | 44.38 | 4.5 | 0.83 | 1.25 |
| 60 min | 68.35 | 17.7 | 0.91 | 1.28 |
| 240 min | 108.89 | 68.9 | 0.95 | 1.16 |

Retracement is the share of the continuation given back by the end of the horizon.

Labels at the 60-minute horizon: ambiguous 36%, cascade 37%, reversal 27%. Per asset and direction in `labels.csv`.

### Fixed-rule trade

Short a down-break (long an up-break) with the full $100,000 reference account; cover once price has given back a set share of the continuation, or at 60 minutes. One position per asset at a time. Costs: taker fee on both orders, a 1-second tape walk capped at 10% of aggressive volume, square-root impact, and funding.

The exit share was chosen on 2022-01-01 to 2023-12-31 only (fold 1's training period): **r25** (mean net -19.35 bps there). All settings tried are in `fixed_rule_choice.csv`.

| Period | Scope | Trades | Mean net (bps) | 95% CI | Mean gross (bps) | Hit rate | Total net (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Whole development period | All assets | 27,519 | -16.40 | -16.84 to -15.91 | 0.27 | 9% | -4,514,215 |
| Whole development period | AVAXUSDT | 6,620 | -24.27 | -25.79 to -22.35 | 1.87 | 16% | -1,607,005 |
| Whole development period | BTCUSDT | 9,234 | -11.80 | -12.01 to -11.60 | -0.10 | 5% | -1,090,070 |
| Whole development period | ETHUSDT | 6,763 | -13.58 | -13.91 to -13.26 | -0.63 | 7% | -918,489 |
| Whole development period | SOLUSDT | 4,902 | -18.33 | -19.07 to -17.60 | 0.03 | 11% | -898,652 |
| Choosing period | All assets | 10,268 | -19.35 | -20.05 to -18.65 | -0.51 | 12% | -1,987,209 |
| Choosing period | AVAXUSDT | 3,102 | -26.62 | -28.38 to -24.94 | 0.51 | 17% | -825,884 |
| Choosing period | BTCUSDT | 2,836 | -13.12 | -13.62 to -12.62 | -1.03 | 7% | -371,964 |
| Choosing period | ETHUSDT | 2,619 | -14.81 | -15.35 to -14.24 | -1.29 | 8% | -387,832 |
| Choosing period | SOLUSDT | 1,711 | -23.47 | -25.10 to -21.86 | -0.30 | 15% | -401,528 |
| After the choosing period | All assets | 17,251 | -14.65 | -15.15 to -14.03 | 0.73 | 8% | -2,527,006 |
| After the choosing period | AVAXUSDT | 3,518 | -22.20 | -24.50 to -18.98 | 3.06 | 16% | -781,120 |
| After the choosing period | BTCUSDT | 6,398 | -11.22 | -11.43 to -11.03 | 0.32 | 4% | -718,106 |
| After the choosing period | ETHUSDT | 4,144 | -12.81 | -13.19 to -12.44 | -0.21 | 6% | -530,656 |
| After the choosing period | SOLUSDT | 3,191 | -15.58 | -16.24 to -14.93 | 0.20 | 8% | -497,123 |

After the choosing period, where the exit share was not fitted, the mean net is -14.65 bps (95% CI -15.15 to -14.03).

![Fixed-rule trade](fixed_rule_cumulative.png)

## RQ4: is the effect larger in thinner markets?

Effect size is the event median minus the control median, each in units of its own 60-minute sigma.

| Rank | Asset | Effect (sigma) | 95% CI | Effect (bps) | Events |
| --- | --- | --- | --- | --- | --- |
| 1 | ETHUSDT | 0.296 | 0.268 to 0.323 | 21.68 | 7,367 |
| 2 | BTCUSDT | 0.276 | 0.249 to 0.301 | 14.37 | 9,670 |
| 3 | AVAXUSDT | 0.271 | 0.243 to 0.298 | 29.12 | 9,586 |
| 4 | SOLUSDT | 0.266 | 0.237 to 0.295 | 21.98 | 5,566 |

AVAX minus BTC: -0.005 sigma, 95% CI -0.041 to 0.031.

![Effect size by asset](rq4_effect_size.png)

## Event table

| Asset | Events |
| --- | --- |
| AVAXUSDT | 10,773 |
| BTCUSDT | 11,020 |
| ETHUSDT | 8,254 |
| SOLUSDT | 6,305 |

Counts are by level type, so an event that merges several level types is counted once per type; `event_counts.csv` has the split. 813 events found no matching control and are left out of the comparisons above.

## Liquidation proxy validation

Validated on the coin-margined perpetuals, because the archive has no USD-M liquidation snapshots. Spearman rank correlation between the proxy and the liquidated quantity per 5-minute window and side, on days that have a snapshot file.

| Contract | Windows | With liquidations | rho, proxy | rho, peak z only | rho, OI drop only |
| --- | --- | --- | --- | --- | --- |
| AVAXUSD_PERP | 179,062 | 1,887 | 0.054 | 0.123 | 0.021 |
| BTCUSD_PERP | 215,880 | 13,945 | 0.095 | 0.252 | 0.031 |
| ETHUSD_PERP | 217,028 | 8,406 | 0.065 | 0.210 | 0.009 |
| SOLUSD_PERP | 208,450 | 3,965 | 0.064 | 0.164 | 0.023 |

Overall rho, weighted by windows: **0.070** against a threshold of 0.5. **H2 uses the open-interest drop alone, and the write-up states that limitation.** The last two columns are context only and were not used for the choice.
