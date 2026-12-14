# Test fixtures

## synthetic_trades.csv

A tiny hand-made tape in the Binance USD-M aggTrades schema for the fictional symbol
`TESTUSDT`. It is synthetic: it contains no Binance data.

Columns: `agg_trade_id, price, quantity, first_trade_id, last_trade_id, transact_time,
is_buyer_maker`. `transact_time` is epoch milliseconds (UTC) starting at
2024-01-01T00:00:00Z. `is_buyer_maker = true` means an aggressive sell.

Encoded event (57 rows):

- Level: 100.00. Price drifts just above it for the first minute.
- Break: a down-break trade prints at 99.95 (level x (1 - 0.05%)) at t = 60 s.
- Cascade: heavy aggressive selling over about five seconds takes price to about 99.40.
- Recovery: a partial reversal over the following two to three minutes, to about 99.75.
