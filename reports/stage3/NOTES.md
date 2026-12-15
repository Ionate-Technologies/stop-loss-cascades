# How to read the Stage 3 results

Hand-written companion to the generated [README.md](README.md). Development period only (1 Jan 2022 - 31 May 2026); the holdout was not read.

## The engine does not match Stage 2 within 5%, and the difference is explained

The engine gives -15.45 bps per trade, Stage 2 -16.40: 5.8% apart. `stage2_walk.csv` undoes the engine's finer timing one change at a time. The last step is the Stage 2 trade, and it lands 0.013 bps from the Stage 2 number, so the whole gap is accounted for.

Nearly all of it is one change (-1.14 bps): Stage 2 filled an order at the average price of each second, the engine fills it trade by trade. About half of the BTC and ETH entries are complete within one second, so the average of a whole second charged them for moves that came after they were done. The effect is mostly on the entry (1.2 bps for BTC, 1.6 for ETH). AVAX, where an entry takes minutes, hardly changes (0.6%). Waiting for the next full second and checking the exit once per second matter little and pull in opposite directions.

The trade-by-trade number is the better one and is used from here on. The conclusion of Stage 2 stands: the rule loses money after costs.

## No cost setting rescues the rule

The rule loses under every setting the plan lists, from -10.7 bps (half the fee) to -25.1 bps (double). Latency hardly matters between 100 and 500 ms. Gross profit is 1.2 bps per trade against about 17 bps of costs.

One day carries part of that gross profit: without 10 Oct 2025 it is 0.9 bps. The largest trade, long AVAX at 21:21:48 that day, made 44% after costs. It is a real crash, but whether an order could have been filled then at 10% of the tape is doubtful.

## A $100,000 order is large for AVAX

The median time to complete an entry is 0.8 seconds in BTC, 1.0 in ETH, 11 in SOL and 155 in AVAX, where the average entry fills only 85% of the order before it is cut off at 300 seconds. The agent in Stage 4 acts every 15 seconds, so in AVAX, and often in SOL, its orders will still be filling when it acts again. The environment has to carry unfinished orders from one step to the next.

## The naive backtester turns the same rule into a sure winner

With every flaw on, the same rule on the same events earns +9.6 bps per trade and wins 32,100 times out of 32,100. That is arithmetic, not skill. An event exists only once price is 5 bps beyond the level; the naive fill sells at the level anyway, and the exit comes after 25% of the move is given back, which is always still beyond the level. Every trade starts with a profit that was never available.

No single flaw is enough: with only one on, the rule still loses. Filling at the touch adds the fake gross profit (9.6 bps), and it takes the missing fees and missing size penalty to keep it.

## What the single-flaw rows do and do not say

- They do not add up to the naive result. The flaws interact, and each changes which events are traded, because a faster exit frees the account for the next event.
- Three flaws cannot touch this rule and are not shown. Their proofs are in `tests/test_backtest_flaws.py`.
- `bar_close_exec` makes the rule worse here (-19.5 bps). A fixed rule cannot pick its moment inside the bar; an agent that learns to might. That is a question for Stage 5.

## Speed

One asset's whole development period, all 12 settings plus the three matching steps, took 157 to 283 seconds on the instance with four assets running at once. That is longer than any single fold, against a limit of 10 minutes.
