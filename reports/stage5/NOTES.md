# How to read the Stage 5 results

Hand-written companion to the generated [README.md](README.md). Test folds of the development period only (windows in `configs/folds.yaml`); the holdout was not read. The definitions were fixed in `docs/decisions.md` before training. Everything under "exploratory" was chosen after seeing the results and decides nothing; the flaw mixes come from `scripts/exploit_checks.py` and are in [exploratory.csv](exploratory.csv).

All results are in basis points (bps) of the $100,000 account per 60-minute episode.

## RQ3 is answered: all of the naive agent's profit disappears

Trained and tested on the naive backtester, the agent reports +10.5 bps per episode. The same policies on the same events lose 81.0 bps on the hardened one. The exploit gap is 91.4 bps (95% CI over 5 seeds 68.1 to 114.8). It is positive for every seed, every asset and every fold.

H3 said the agent would earn most of its backtest profit from simulator flaws. None of the profit survives. Exploratory: without 10 Oct 2025 the two numbers are +10.0 and -81.0, so the crash does not drive the result. Of the episodes that made money on the naive backtester, 2.6% also did on the hardened one.

## What the agent learned: trade small moves as if trading were free

The agent opens about 12 positions an hour and holds each for under a minute. On the hardened backtester it still makes 8.8 bps per episode before costs, against 75.9 of fees and 13.9 of impact. Random trades of the same shape lose 90.2 in total (95% interval 83.9 to 95.6), so the trades carry a little information, worth about a tenth of what they cost.

So the gap is mostly not invented price moves. It is mostly a habit of trading that only makes sense when trading costs nothing. The gap is largest in BTC (132.6) and smallest in AVAX (28.5) because the agent trades BTC almost three times as often; it does not mean AVAX is safer to backtest.

## Which flaw

**Missing fees and funding matter most.** An agent trained with only that flaw opens 36 positions an hour and loses 208.7 bps when the costs are charged. Repairing only that flaw costs the naive agent 130.7 bps.

**No single flaw was enough to report a profit.** All seven single-flaw averages are below zero even on their own flawed backtester. The naive agent's profit needs several flaws at once.

**The six other single-flaw gaps are close to zero, and this is not evidence that those flaws are harmless.** With fees still charged, most of these agents learned to trade rarely, and a flaw cannot show in an agent that does not trade. The intervals come from 3 seeds and are wide for bar-close fills (-13.6 to 5.7).

**The repair column depends on the other flaws.** Repairing fill-at-touch alone removes nearly all of the naive profit in fold 4 (12.0 to 0.2), which looks as if that flaw made it. Exploratory: it is mostly an interaction. Without the touch fill, stops and targets fall back to the bar-close fill, and 56% of positions then close at exactly their entry price. With both price flaws repaired, 2% do and the profit is 3.9. The bar-close flaw on its own makes this agent worse, not better (gross 10.3 to -0.4). These rows should not be read as shares of the gap.

**Survivorship cannot be judged here.** The flaw changes which coins exist, so it does nothing to variant A, which trades four coins that are all still listed. For the agents trained on 20 coins the gap is -0.2 bps, and the result of the control (B20) ranges from -0.7 to -30.5 over 3 seeds.

## The hardened agent learns that the best trade is none

Variant B trades in 9% of episodes and averages -4.9 bps (95% CI -9.8 to 0.0). Of its 20 policies, 4 never trade, 15 lose money and 1 gains 0.2 bps. It does no better than random trades of the same shape (-5.2). It beats the fixed rule (-13.9) only by trading less.

This agrees with Stages 2 and 4: level breaks have an effect, and it is smaller than the cost of trading it. Doing nothing would have scored 0, so PPO did not always find the best policy. That some variants lose money on the backtester they trained on (C4 to C7, for example) has the same cause.

## Limits

- One algorithm, one configuration and one network size. Another agent could exploit the flaws more or less.
- The configuration was tuned for variant B, as planned. Variant A may be undertrained: its training curves are still rising slightly at 5 million steps, which would make the reported naive profit an underestimate.
- Account size is fixed and does not compound, so losses add up and a drawdown can exceed 100% of the account (201,597 bps for variant A).
- The intervals for policies cover differences between seeds, not between market periods.
