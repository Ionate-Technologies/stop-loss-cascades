# Data quality: coin-margined validation contracts, 2023-06-25 to 2024-10-14

Checks per symbol-day on the aggTrades tape: a silence between trades of more than 60 seconds, a repeated trade ID, a price more than 20% from the median of its minute, and a day with no data. A day failing an applied check is excluded from the study. Trades the archive repeats are removed before the checks run. The gap check is reported but does not exclude a day here: these contracts trade thinly and a quiet minute is normal.

## Summary

| Symbol | Days expected | Days excluded | Missing | With gaps | With duplicate IDs | With price outliers | Repaired | Kept by exception |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AVAXUSD_PERP | 478 | 0 | 0 | 443 | 0 | 0 | 0 | 0 |
| BTCUSD_PERP | 478 | 0 | 0 | 173 | 0 | 0 | 0 | 0 |
| ETHUSD_PERP | 478 | 0 | 0 | 126 | 0 | 0 | 0 | 0 |
| SOLUSD_PERP | 478 | 0 | 0 | 201 | 0 | 0 | 0 | 0 |

## Days kept by exception

None.

## Repaired days

None.

## Excluded days

None.
