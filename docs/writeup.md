# How a backtester manufactures alpha

**A case study on stop-loss cascades in crypto perpetuals.**

Devaansh Pathak (Ionate Technologies), December 2026. Text and figures: CC BY 4.0. Code: Apache-2.0.

> Historical research only. There is no live or paper trading in this project and no order-placement code. It publishes no current levels, live signals or buy/sell guidance. Nothing here is financial advice.

## Summary

We trained the same reinforcement-learning agent twice on the same market data. Once the backtester had seven common flaws. Once it had none. Then we tested both agents on the realistic one.

- **All of the profit came from the backtester.** The agent trained with the flaws reports +10.5 bps per hour-long episode. On the realistic backtester the same agent, on the same events, loses 81.0 bps. We call the difference, 91.4 bps, the **exploit gap**.
- **It repeats on unseen data.** On six locked months, tested once at the end, the same comparison gives +6.5 and -63.4 bps: a gap of 69.9 bps.
- **The market effect it was trading is real.** After price breaks a widely watched level, it travels 20.5 bps further within the hour than after a matched random moment.
- **The effect is too small to trade.** A simple rule that trades the break earns 1.2 bps before costs and loses 15.5 after them. It loses under every cost setting we tried.
- **Trained honestly, the agent mostly learns not to trade.** It trades in 9% of episodes and still loses 4.9 bps on average. Doing nothing would have scored zero.

One basis point (bp) is 0.01% of the $100,000 account used throughout.

![The same agents on both backtesters](../reports/summary/gap.png)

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

Intervals for the agents are over 5 training seeds. The others are over days of data.

## 1. The question

Traders put their stop-loss orders in obvious places: yesterday's low, last week's high, a round number. When price reaches such a level, the stops become market orders and push price further, which can trigger more stops. Osler found this pattern in currency markets: stop orders cluster just beyond round numbers, and price moves faster once it gets there (Osler 2003, 2005). In crypto perpetual futures, forced liquidations can add to it.

That makes a tempting trading idea, and a good test of something else. A learning agent will find whatever its simulator rewards. If the simulator is wrong, the agent learns the error. So we ask two things:

> Is the cascade real? And when an agent trained on it looks profitable, how much of that profit is the market, and how much is the backtester?

Four research questions were written down with pass criteria before any data was examined, and are all reported here:

| | Question | Result |
|---|---|---|
| RQ1 | Does price move further after a level break than after a matched random move, and can a fixed rule profit from it after costs? | The first part yes, the second no. **Not met**, as both were required. |
| RQ2 | Can a model tell at the break whether it will run on or reverse? | **Met.** |
| RQ3 | How much of an agent's backtest profit comes from simulator flaws? | **All of it.** |
| RQ4 | Is the effect larger in thinner markets? | **No**, once each market is measured against its own volatility. |

## 2. Data and design

**Data.** Every trade in four Binance USD-M perpetuals (BTCUSDT, ETHUSDT, SOLUSDT, AVAXUSDT) from January 2022 to November 2026: 6.3 billion trades, all from Binance's free public archive. Days with missing or broken data are dropped (1.8% of asset-days).

**Levels.** The previous day's and week's high and low, the 52-week high and low, 4-hour swing highs and lows, and round numbers. Each level carries the time it became known, and is never used before that.

**Events.** A level is broken when a trade prints 0.05% beyond it, after price was on the other side within the last hour. That gives 33,002 breaks in the development period and 2,928 in the holdout.

**Splits.** January 2022 to May 2026 is the development period, with four walk-forward folds: train on the past, test on the months that follow. June to November 2026 was locked and evaluated once, after the code and every setting were frozen.

**Two backtesters, one engine.** The hardened mode replays the actual trades. An order waits 250 ms, then takes at most 10% of each trade on its side of the market, pays 5 bps in fees, pays a price impact that grows with the square root of its size (Tóth et al. 2011), and pays funding. The naive mode switches on seven flaws:

| Flaw | What it does |
|---|---|
| Lookahead levels | Uses today's final high and low during the day |
| Fill at touch | Fills an order at exactly the level, stop or target price |
| No size slippage | Fills any size at one price |
| No costs | Charges no fees and no funding |
| Bar-close fills | Fills at the close of the current 1-minute bar |
| Survivorship | Includes only coins that still exist today |
| Optimistic intrabar | Assumes the target was hit first when a bar touches both target and stop |

Each flaw is a separate switch, and each has a test that fails when only that flaw is on.

**The agent.** PPO (Schulman et al. 2017) from Stable-Baselines3 (Raffin et al. 2021). An episode starts at a level break and lasts 60 minutes. Every 15 seconds the agent picks a position: flat, half or full size, long or short, with or without a stop and target. Its reward is the change in account value after costs, with a penalty for drawdown.

## 3. The effect is real, and too small to trade

Each break is compared with up to five control moments: same coin, same hour of day, similar volatility and the same size of move in the hour before, but no level nearby. In the hour after a break, price travels a median 63.3 bps in the direction of the break at its furthest point, against 42.8 for the controls. The difference is 20.5 bps (95% CI 18.5 to 22.6), and it appears in all four coins.

![Breaks against matched controls](../reports/stage2/rq1_events_vs_controls.png)

That number is the furthest point, not where price ends up. Holding for the full hour earns about nothing even before costs. A break is followed by a wider swing, not by a drift that a trader can keep.

The fixed rule trades with the break and leaves when price has given back a quarter of its move. It earns 1.2 bps per trade before costs, pays 9.6 in fees and 7.1 in price impact, and ends at -15.5. It loses in every coin, level type, direction and market regime. Halving the fees still leaves it at -10.6.

![What is earned before costs, and what is paid](../reports/summary/costs.png)

**Prediction has the same problem.** A LightGBM model separates breaks that run on from breaks that reverse with an AUC of 0.643, against 0.598 for a model that sees only volatility and time of day (0.5 is a coin flip). That meets our criterion. But the fifth of events it is most confident about still loses 5.6 bps after costs, leaving out the crash of 10 October 2025 (an exploratory check, made after seeing the results).

**Open interest.** Larger drops in open interest go with larger moves, as forced selling would suggest. The correlation is tiny (0.049), and all of it falls in the first five minutes, when the two measurements overlap. We do not read it as evidence that liquidations drive the rest of the move.

## 4. The flawed backtester turns the losing rule into a sure winner

Before any learning, we ran the same fixed rule through the naive backtester. It earns +9.6 bps per trade and wins **32,100 trades out of 32,100**.

That is arithmetic, not skill. A break only exists once price is already beyond the level, but the naive backtester still fills the order at the level. Every trade starts with a profit that nobody could have had.

![The fixed rule under each cost setting and flaw](../reports/stage3/scenarios.png)

No single flaw is enough. With any one of them on, the rule still loses.

## 5. What the agent learns

We trained 64 agents for the main experiment: five seeds on four folds for each backtester, plus agents with one flaw at a time and three controls. The settings were tuned on the hardened backtester and frozen first.

**Trained naive**, the agent learns to trade constantly. On the hardened backtester it opens about 12 positions an hour and holds each for under a minute. Its trades are not worthless: they earn 8.8 bps per episode before costs. But it pays 75.9 in fees and 13.9 in impact to get them. It learned a habit that only makes sense when trading is free.

**Trained hardened**, it mostly stops trading. Of 20 agents, four never trade, 15 lose a little and one gains 0.2 bps.

The gap is above zero for every seed, coin and fold, and does not depend on the crash of October 2025.

![One event, with and without the missing costs](../reports/stage5/replay_no_costs.png)

*One episode of an agent trained without costs: BTC on 7 August 2025. Top: price. Middle: the agent's position. Bottom: its result with the flaw and without it.*

### Which flaw did it?

![Profit from each flaw alone](../reports/stage5/attribution.png)

- **Missing costs do the most damage.** An agent trained with only that flaw opens 36 positions an hour, and loses 208.7 bps once costs are charged.
- **No single flaw was enough to show a profit.** It takes several together, as with the fixed rule.
- **The other six look harmless alone, and that is misleading.** With fees still charged, those agents rarely trade, and a flaw cannot show in an agent that does nothing.
- **Flaws hide each other.** In the naive agent, repairing only the touch fill removes nearly all of its profit (12.0 to 0.2 bps in the last fold). But most of that is the bar-close flaw taking over: 56% of positions then open and close at the same price. Repair both and the profit is 3.9. Switching flaws off one at a time does not say how much each is worth.

## 6. The holdout

The last six months were kept aside. We wrote down what would be reported, rehearsed the run on months whose answers we already knew (it matched exactly), froze and tagged the code, and ran it once.

Every criterion came out the same way as in development. Three things are weaker:

- The model's lead over volatility and time, and the open-interest correlation, only just clear zero.
- The naive agent's trades no longer beat random trades of the same shape.
- The exploit gap is smaller, 69.9 against 91.4 bps. The period was calmer, but we did not test whether that explains it.

We also ask whether the best of everything we tried could be luck. Across all 94 training runs, the Deflated Sharpe Ratio (Bailey and López de Prado 2014) of the best is 0.000. There is no sign of skill.

## 7. What to take from this

- **A profitable backtest is a claim about the simulator first.** The agent did its job: it found what the simulator paid for.
- **Charge costs during training, not after.** An agent trained without them learns to trade all the time. Adding costs to the final test shows the loss but does not fix the habit.
- **Test flaws together.** One at a time, six of our seven looked harmless.
- **Report the gap.** Scoring one policy on a naive and a realistic backtester takes minutes, and shows how much of a result depends on the simulator.

## 8. Limits

- **One exchange, four coins, one kind of event.** We do not claim the size of the gap transfers to other markets or strategies.
- **One algorithm with one configuration.** Another agent could exploit the flaws more, or find something this one missed. The settings were tuned for the hardened agent, and the naive one was still improving slightly when training ended.
- **The hardened backtester is a model too.** Free order-book history does not exist, so slippage is estimated from trades. The fixed rule loses across every fee, latency and impact setting we tried. The agents were tested with one setting only.
- **The controls are imperfect.** A break happens at the moment price makes a new extreme. Some of the 20.5 bps may come from that moment and not from the level.
- **Liquidations were not measured directly.** Our proxy was meant to be checked against liquidation data. It matched poorly (a rank correlation of 0.07 against the 0.5 we required), so the fallback, open interest, was used. It matches no better.
- **Survivorship was not really tested.** The four main coins all still exist, and the runs on 20 coins vary too much between seeds to say anything.
- **The holdout was calm.** None of its days counts as a crash under our definition, so it says nothing about crashes.
- **The rules were fixed in our own repository, not a public registry.** Its history shows when each was written. The holdout months had been converted and checked for data quality earlier, but no break or result in them was computed until the final run.
- **The plan changed along the way.** The main changes: the agent was given optional stops and targets, because without them one flaw could not act; the liquidation check used coin-margined contracts, because the archive has no others; and three control runs were added. Every change is dated in [decisions.md](decisions.md).

## 9. Reproduce it

Every number above comes from a file under [`reports/`](../reports/). [reproduce.md](reproduce.md) goes from the public download to all of them. Binance's raw data is not redistributed here; the scripts fetch it from the source.

| Topic | Results | Notes |
|---|---|---|
| The effect, the fixed rule, RQ4 | [stage2](../reports/stage2/README.md) | [notes](../reports/stage2/NOTES.md) |
| The backtester and its flaws | [stage3](../reports/stage3/README.md) | [notes](../reports/stage3/NOTES.md) |
| Prediction and open interest | [stage4](../reports/stage4/README.md) | [notes](../reports/stage4/NOTES.md) |
| The agents and the exploit gap | [stage5](../reports/stage5/README.md) | [notes](../reports/stage5/NOTES.md) |
| The holdout | [holdout](../reports/holdout/README.md) | [notes](../reports/holdout/NOTES.md) |
| Splits by regime, coin, level and direction | [robustness](../reports/robustness/README.md) | |

## References

- Bailey, D. H., López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management*, 40(5), 94-107.
- Osler, C. L. (2003). Currency Orders and Exchange Rate Dynamics: An Explanation for the Predictive Success of Technical Analysis. *Journal of Finance*, 58(5), 1791-1819.
- Osler, C. L. (2005). Stop-loss orders and price cascades in currency markets. *Journal of International Money and Finance*, 24(2), 219-241.
- Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., Dormann, N. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. *Journal of Machine Learning Research*, 22(268), 1-8.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J., Bouchaud, J.-P. (2011). Anomalous price impact and the critical nature of liquidity in financial markets. *Physical Review X*, 1, 021006.
