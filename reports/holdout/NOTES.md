# How to read the holdout results

Hand-written companion to the generated [README.md](README.md), written after the run. The README and the CSV files are committed exactly as the run produced them, in their own commit. The run was made once, at the tagged commit `v0.9.0-rc1`, and finished on the first attempt. Six months of data, 2,928 events, 1,686 episodes; 27 October 2026 was dropped for all four assets because of a gap in the trades.

## The main results repeat

| | Development | Holdout |
|---|---|---|
| Move after a break, events minus controls | +20.5 bps (18.5 to 22.6) | +13.8 bps (9.5 to 17.5) |
| Fixed rule after costs | -15.5 bps per trade | -13.3 bps (-14.0 to -12.7) |
| RQ2: LightGBM AUC | 0.643 (0.632 to 0.653) | 0.652 (0.622 to 0.680) |
| RQ2: lead over volatility and time | 0.045 (0.034 to 0.055) | 0.027 (0.001 to 0.051) |
| H2: correlation with the open-interest drop | +0.049 (0.037 to 0.061) | +0.045 (0.003 to 0.086) |
| RQ3: naive agent on the naive backtester | +10.5 bps per episode | +6.5 bps |
| RQ3: the same agent on the hardened backtester | -81.0 bps | -63.4 bps |
| RQ3: exploit gap | 91.4 bps (68.1 to 114.8) | 69.9 bps (41.0 to 98.8) |
| Agent trained on the hardened backtester | -4.9 bps (-9.8 to 0.0) | -3.0 bps (-8.4 to 2.4) |

Every criterion has the same outcome as in development. Level breaks move prices further than matched moments do, the move is smaller than the cost of trading it, and an agent trained on a flawed backtester reports a profit that turns into a large loss under realistic execution.

## What is weaker

- **RQ2 and H2 only just pass.** The lower ends of their intervals are 0.001 and 0.003. The AUC itself holds up; what shrinks is its lead over a model that sees only volatility and the time of day.
- **The effect and the gap are smaller in bps.** The holdout was calmer than most of the development period, and moves in bps shrink with volatility. Whether that explains all of it was not tested.
- **The naive agent no longer beats random trades.** On the hardened backtester it loses 63.4 bps against 65.9 for random trades of the same shape (95% interval 61.1 to 70.3).

## RQ4: thinner markets

The effect is not larger in AVAX than in BTC once each is measured against its own volatility (-0.020 sigma, 95% CI -0.132 to 0.132), as in development. In bps it is larger in AVAX, because AVAX moves more. The order of the four assets differs from development, and their intervals overlap in both periods.

## Robustness

See [../robustness/](../robustness/README.md). The fixed rule loses money in every regime, asset, level type and direction, in both periods. The exploit gap is above zero in every group. The move after a break is larger than after controls in every group except 52-week levels in the holdout, where there are only 12 events and the interval is too wide to say anything.

**No holdout day counts as a crash.** The labels use the development period's cut points, and 30-day volatility stayed below the crash threshold or came without a large fall. The holdout therefore says nothing about crashes. The development period has 5,227 crash events and the same conclusions hold there.

## Deflated Sharpe Ratio

94 runs were tried and the ratio of the best is 0.000: there is no evidence of skill. The benchmark is very high because many runs lose steadily, so the number says little more than that. The best run's uncorrected probability of 0.945 should not be read as a near miss: it is the best of 94, it traded in 0.1% of its episodes, and its result rests on a handful of trades.
