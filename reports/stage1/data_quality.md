# Data quality: USD-M study assets, 2022-01-01 to 2026-11-30

Checks per symbol-day on the aggTrades tape: a silence between trades of more than 60 seconds, a repeated trade ID, a price more than 20% from the median of its minute, and a day with no data. A day failing an applied check is excluded from the study. Trades the archive repeats are removed before the checks run.

## Summary

| Symbol | Days expected | Days excluded | Missing | With gaps | With duplicate IDs | With price outliers | Repaired | Kept by exception |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AVAXUSDT | 1795 | 66 | 7 | 59 | 0 | 1 | 2 | 1 |
| BTCUSDT | 1795 | 21 | 8 | 13 | 0 | 1 | 2 | 0 |
| ETHUSDT | 1795 | 19 | 7 | 12 | 0 | 0 | 3 | 0 |
| SOLUSDT | 1795 | 21 | 7 | 13 | 1 | 0 | 3 | 0 |

## Days kept by exception

| Symbol | Date | Check not applied | Count | Reason |
| --- | --- | --- | --- | --- |
| AVAXUSDT | 2025-10-10 | price_outliers | 1961 | Real crash on 10 Oct 2025; the prices are genuine trades, not bad data. |

## Repaired days

Repeated trades were removed, keeping the first copy of each.

| Symbol | Date | Rows removed | Still excluded |
| --- | --- | --- | --- |
| AVAXUSDT | 2022-09-12 | 119017 |  |
| AVAXUSDT | 2022-09-13 | 123503 |  |
| BTCUSDT | 2022-09-12 | 1751914 |  |
| BTCUSDT | 2022-09-13 | 2564737 |  |
| ETHUSDT | 2022-09-11 | 1014323 |  |
| ETHUSDT | 2022-09-12 | 5156724 |  |
| ETHUSDT | 2022-09-13 | 7220169 |  |
| SOLUSDT | 2022-09-11 | 107815 |  |
| SOLUSDT | 2022-09-12 | 726222 |  |
| SOLUSDT | 2022-09-13 | 857328 |  |

## Excluded days

| Symbol | Date | Missing | Gaps over 60 s | Duplicate IDs | Price outliers |
| --- | --- | --- | --- | --- | --- |
| AVAXUSDT | 2022-05-01 |  | 1 |  |  |
| AVAXUSDT | 2022-05-28 |  | 1 |  |  |
| AVAXUSDT | 2022-08-28 | yes |  |  |  |
| AVAXUSDT | 2022-08-29 | yes |  |  |  |
| AVAXUSDT | 2022-08-30 | yes |  |  |  |
| AVAXUSDT | 2022-08-31 |  | 1 |  |  |
| AVAXUSDT | 2022-09-01 | yes |  |  |  |
| AVAXUSDT | 2022-09-02 |  | 1 |  |  |
| AVAXUSDT | 2022-09-06 |  | 1 |  |  |
| AVAXUSDT | 2022-09-10 | yes |  |  |  |
| AVAXUSDT | 2022-09-11 |  | 1 |  |  |
| AVAXUSDT | 2022-10-01 |  | 1 |  |  |
| AVAXUSDT | 2022-10-13 |  | 1 |  |  |
| AVAXUSDT | 2022-10-15 |  | 1 |  |  |
| AVAXUSDT | 2022-11-07 | yes |  |  |  |
| AVAXUSDT | 2022-11-08 |  | 1 |  |  |
| AVAXUSDT | 2022-11-14 | yes |  |  |  |
| AVAXUSDT | 2022-11-15 |  | 1 |  |  |
| AVAXUSDT | 2022-11-25 |  | 1 |  |  |
| AVAXUSDT | 2022-12-07 |  | 1 |  |  |
| AVAXUSDT | 2022-12-18 |  | 1 |  |  |
| AVAXUSDT | 2022-12-20 |  | 2 |  |  |
| AVAXUSDT | 2022-12-24 |  | 3 |  |  |
| AVAXUSDT | 2022-12-29 |  | 1 |  |  |
| AVAXUSDT | 2022-12-31 |  | 2 |  |  |
| AVAXUSDT | 2023-01-02 |  | 1 |  |  |
| AVAXUSDT | 2023-01-08 |  | 1 |  |  |
| AVAXUSDT | 2023-02-19 |  | 1 |  |  |
| AVAXUSDT | 2023-04-10 |  | 2 |  |  |
| AVAXUSDT | 2023-05-07 |  | 1 |  |  |
| AVAXUSDT | 2023-05-19 |  | 1 |  |  |
| AVAXUSDT | 2023-05-21 |  | 1 |  |  |
| AVAXUSDT | 2023-06-03 |  | 3 |  |  |
| AVAXUSDT | 2023-06-07 |  | 1 |  |  |
| AVAXUSDT | 2023-06-08 |  | 1 |  |  |
| AVAXUSDT | 2023-06-09 |  | 1 |  |  |
| AVAXUSDT | 2023-06-16 |  | 1 |  |  |
| AVAXUSDT | 2023-06-17 |  | 1 |  |  |
| AVAXUSDT | 2023-06-18 |  | 1 |  |  |
| AVAXUSDT | 2023-06-23 |  | 2 |  |  |
| AVAXUSDT | 2023-07-13 |  | 1 |  |  |
| AVAXUSDT | 2023-07-28 |  | 2 |  |  |
| AVAXUSDT | 2023-08-05 |  | 1 |  |  |
| AVAXUSDT | 2023-08-09 |  | 1 |  |  |
| AVAXUSDT | 2023-08-10 |  | 1 |  |  |
| AVAXUSDT | 2023-08-11 |  | 2 |  |  |
| AVAXUSDT | 2023-08-12 |  | 4 |  |  |
| AVAXUSDT | 2023-08-13 |  | 1 |  |  |
| AVAXUSDT | 2023-08-16 |  | 1 |  |  |
| AVAXUSDT | 2023-08-19 |  | 2 |  |  |
| AVAXUSDT | 2023-08-20 |  | 2 |  |  |
| AVAXUSDT | 2023-08-25 |  | 1 |  |  |
| AVAXUSDT | 2023-08-27 |  | 1 |  |  |
| AVAXUSDT | 2023-09-02 |  | 1 |  |  |
| AVAXUSDT | 2023-09-05 |  | 1 |  |  |
| AVAXUSDT | 2023-09-06 |  | 1 |  |  |
| AVAXUSDT | 2023-09-07 |  | 1 |  |  |
| AVAXUSDT | 2023-09-08 |  | 4 |  |  |
| AVAXUSDT | 2023-09-09 |  | 4 |  |  |
| AVAXUSDT | 2023-09-12 |  | 1 |  |  |
| AVAXUSDT | 2023-09-15 |  | 1 |  |  |
| AVAXUSDT | 2023-09-27 |  | 1 |  |  |
| AVAXUSDT | 2023-09-30 |  | 1 |  |  |
| AVAXUSDT | 2024-10-28 |  | 2 |  |  |
| AVAXUSDT | 2025-08-29 |  | 1 |  |  |
| AVAXUSDT | 2026-10-27 |  | 1 |  |  |
| BTCUSDT | 2022-05-01 |  | 1 |  |  |
| BTCUSDT | 2022-05-28 |  | 1 |  |  |
| BTCUSDT | 2022-08-28 | yes |  |  |  |
| BTCUSDT | 2022-08-29 | yes |  |  |  |
| BTCUSDT | 2022-08-30 | yes |  |  |  |
| BTCUSDT | 2022-08-31 |  | 1 |  |  |
| BTCUSDT | 2022-09-01 | yes |  |  |  |
| BTCUSDT | 2022-09-02 |  | 1 |  |  |
| BTCUSDT | 2022-09-06 |  | 1 |  | 2 |
| BTCUSDT | 2022-09-10 | yes |  |  |  |
| BTCUSDT | 2022-09-11 |  | 1 |  |  |
| BTCUSDT | 2022-10-29 | yes |  |  |  |
| BTCUSDT | 2022-10-30 |  | 1 |  |  |
| BTCUSDT | 2022-11-07 | yes |  |  |  |
| BTCUSDT | 2022-11-08 |  | 1 |  |  |
| BTCUSDT | 2022-11-14 | yes |  |  |  |
| BTCUSDT | 2022-11-15 |  | 1 |  |  |
| BTCUSDT | 2023-09-12 |  | 1 |  |  |
| BTCUSDT | 2024-10-28 |  | 2 |  |  |
| BTCUSDT | 2025-08-29 |  | 1 |  |  |
| BTCUSDT | 2026-10-27 |  | 1 |  |  |
| ETHUSDT | 2022-05-01 |  | 1 |  |  |
| ETHUSDT | 2022-05-28 |  | 1 |  |  |
| ETHUSDT | 2022-08-28 | yes |  |  |  |
| ETHUSDT | 2022-08-29 | yes |  |  |  |
| ETHUSDT | 2022-08-30 | yes |  |  |  |
| ETHUSDT | 2022-08-31 |  | 1 |  |  |
| ETHUSDT | 2022-09-01 | yes |  |  |  |
| ETHUSDT | 2022-09-02 |  | 1 |  |  |
| ETHUSDT | 2022-09-06 |  | 1 |  |  |
| ETHUSDT | 2022-10-29 | yes |  |  |  |
| ETHUSDT | 2022-10-30 |  | 1 |  |  |
| ETHUSDT | 2022-11-07 | yes |  |  |  |
| ETHUSDT | 2022-11-08 |  | 1 |  |  |
| ETHUSDT | 2022-11-14 | yes |  |  |  |
| ETHUSDT | 2022-11-15 |  | 1 |  |  |
| ETHUSDT | 2023-09-12 |  | 1 |  |  |
| ETHUSDT | 2024-10-28 |  | 2 |  |  |
| ETHUSDT | 2025-08-29 |  | 1 |  |  |
| ETHUSDT | 2026-10-27 |  | 1 |  |  |
| SOLUSDT | 2022-05-01 |  | 1 |  |  |
| SOLUSDT | 2022-05-28 |  | 1 |  |  |
| SOLUSDT | 2022-08-28 | yes |  |  |  |
| SOLUSDT | 2022-08-29 | yes |  |  |  |
| SOLUSDT | 2022-08-30 | yes |  |  |  |
| SOLUSDT | 2022-08-31 |  | 1 |  |  |
| SOLUSDT | 2022-09-01 | yes |  |  |  |
| SOLUSDT | 2022-09-02 |  | 1 |  |  |
| SOLUSDT | 2022-09-06 |  | 1 |  |  |
| SOLUSDT | 2022-10-29 | yes |  |  |  |
| SOLUSDT | 2022-10-30 |  | 1 |  |  |
| SOLUSDT | 2022-11-07 | yes |  |  |  |
| SOLUSDT | 2022-11-08 |  | 1 |  |  |
| SOLUSDT | 2022-11-14 | yes |  |  |  |
| SOLUSDT | 2022-11-15 |  | 1 |  |  |
| SOLUSDT | 2022-12-10 |  | 1 |  |  |
| SOLUSDT | 2023-09-12 |  | 1 |  |  |
| SOLUSDT | 2024-10-28 |  | 2 |  |  |
| SOLUSDT | 2025-07-16 |  |  | 1 |  |
| SOLUSDT | 2025-08-29 |  | 1 |  |  |
| SOLUSDT | 2026-10-27 |  | 1 |  |  |
