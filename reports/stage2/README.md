# Stage 2: event study

Development period only, 2022-01-01 to 2026-05-31. The locked holdout was not read. Nothing here is a trading recommendation.

## RQ1: does a level break continue further than a matched random move?

Pass criterion, set before any data was examined: the median continuation at level breaks exceeds the matched baseline with a bootstrap 95% CI excluding zero, and the fixed-rule trade has a positive mean net return after the hardened cost model.

- **Continuation, 60-minute horizon, all assets pooled:** events 63.32 bps against controls 42.83 bps. Difference 20.50 bps, 95% CI 18.52 to 22.57 (32,189 events, 159,761 controls). Above zero.
- **Fixed-rule trade after costs:** mean net -16.56 bps per trade, 95% CI -16.94 to -16.19 (27,397 trades). Not positive.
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

The exit share was chosen on 2022-01-01 to 2023-12-31 only (fold 1's training period): **r25** (mean net -19.33 bps there). All settings tried are in `fixed_rule_choice.csv`.

| Period | Scope | Trades | Mean net (bps) | 95% CI | Mean gross (bps) | Hit rate | Total net (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Whole development period | All assets | 27,397 | -16.56 | -16.94 to -16.19 | 0.03 | 9% | -4,537,101 |
| Whole development period | AVAXUSDT | 6,591 | -24.94 | -26.04 to -23.91 | 0.88 | 16% | -1,643,510 |
| Whole development period | BTCUSDT | 9,211 | -11.82 | -12.02 to -11.61 | -0.11 | 5% | -1,088,407 |
| Whole development period | ETHUSDT | 6,733 | -13.58 | -13.90 to -13.26 | -0.62 | 7% | -914,035 |
| Whole development period | SOLUSDT | 4,862 | -18.33 | -19.07 to -17.60 | 0.02 | 11% | -891,149 |
| Choosing period | All assets | 10,227 | -19.33 | -20.03 to -18.62 | -0.51 | 12% | -1,976,682 |
| Choosing period | AVAXUSDT | 3,083 | -26.60 | -28.32 to -24.91 | 0.50 | 17% | -819,957 |
| Choosing period | BTCUSDT | 2,833 | -13.12 | -13.62 to -12.63 | -1.03 | 7% | -371,665 |
| Choosing period | ETHUSDT | 2,608 | -14.80 | -15.34 to -14.23 | -1.28 | 8% | -385,947 |
| Choosing period | SOLUSDT | 1,703 | -23.44 | -25.07 to -21.82 | -0.29 | 15% | -399,113 |
| After the choosing period | All assets | 17,170 | -14.91 | -15.29 to -14.54 | 0.35 | 8% | -2,560,420 |
| After the choosing period | AVAXUSDT | 3,508 | -23.48 | -24.74 to -22.25 | 1.21 | 16% | -823,553 |
| After the choosing period | BTCUSDT | 6,378 | -11.24 | -11.44 to -11.04 | 0.30 | 4% | -716,742 |
| After the choosing period | ETHUSDT | 4,125 | -12.80 | -13.18 to -12.43 | -0.20 | 6% | -528,088 |
| After the choosing period | SOLUSDT | 3,159 | -15.58 | -16.24 to -14.92 | 0.19 | 8% | -492,036 |

After the choosing period, where the exit share was not fitted, the mean net is -14.91 bps (95% CI -15.29 to -14.54).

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
