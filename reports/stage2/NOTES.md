# Stage 2: how to read the results

Written by hand on 15 Dec 2026, beside the generated [README.md](README.md).

## Gate outcome

The RQ1 pass criterion has two parts and both must hold.

- **Continuation: met.** At 60 minutes the median continuation after a level break is 20.5 bps larger than after a matched control moment (95% CI 18.5 to 22.6), and 36 of the 40 asset x level type x direction cells differ from their controls after the Benjamini-Hochberg correction. The four that do not are 52-week levels with 8 to 39 events.
- **Fixed-rule trade: not met.** The trade loses 16.4 bps per trade after costs (95% CI -16.8 to -15.9). It earns nothing before costs either: the mean gross return is 0.27 bps, all of it from the crash of 10 Oct 2025 (-0.01 bps without that day), and every exit setting tried on the choosing period had a negative gross mean, including holding for the full hour (-2.0 bps).

So the criterion is **not met**. By the plan's gate, the write-up's framing is "how backtesters manufacture alpha", Stage 4 shrinks to one day (the classifier check only), and Stages 3 and 5 go ahead unchanged.

## What the two halves say together

After a break, price travels further in the break's direction at some point in the next hour than it does after a matched random moment. But it does not end the hour further in that direction: holding the position for the hour earns about nothing before costs. The break is followed by a wider excursion, not by a drift a trader can keep. Costs of about 10 bps in fees and 7 bps in impact per round trip then decide the result.

## Cautions

- **The control match on volatility is coarse.** Controls share the event's hour, its sigma tercile and its 60-minute move, but a break happens at the instant price is making a new local extreme, and a control is a minute boundary. Some of the 20.5 bps may be short-term volatility at that instant, not the level. In sigma units the difference is 0.27 to 0.30 for every asset.
- **Break timing is to the second.** A break is timed at the second its trade printed, and the fixed-rule trade starts filling in the next second. Stage 3's trade-by-trade model replaces this.
- **Round numbers dominate the count.** 19,222 of the 35,472 event-level pairs are round numbers. Previous-day, previous-week and swing levels show the same sign and a similar size (differences of 20 to 27 bps on average across their cells).
- **Impact is heavy for the thinner assets.** With Y = 1.0 the impact term alone is about 7 bps per round trip on average. The sensitivity runs (Y = 0.5 and 2.0) belong to Stage 3.

## RQ4

In bps the effect is largest for AVAX (29.1) and smallest for BTC (14.4), but that follows their volatility. In sigma units the four assets are within 0.27 to 0.30, and AVAX minus BTC is -0.005 sigma (95% CI -0.041 to 0.031). There is no evidence that the effect is larger in the thinner market.

## Liquidation proxy

The proxy's rank correlation with coin-margined liquidations is 0.07 against the 0.5 threshold, so by the rule H2 uses the open-interest drop alone. Two things the write-up must say:

- The open-interest drop alone tracks liquidations even less (0.01 to 0.03). The rule was fixed in advance and is followed, but the fallback is not a better measure.
- The peak volume z-score without the open-interest condition does best (0.12 to 0.25). It was not a candidate under the rule and was not used to choose. H2 will report it as a secondary, exploratory measure that does not decide the result; this was declared before H2 was tested.

About 94% of 5-minute windows have no reported liquidation at all, and the snapshot feed is sampled, which caps any rank correlation over all windows. The mechanics were checked: the largest liquidations line up with the largest volume spikes, and same-side volume correlates more than opposite-side volume.

## Correction, 15 Dec 2026

Stage 3 found two bugs in the fixed-rule trade. Only that trade was affected; the events, RQ1, RQ4, labels and proxy results are unchanged.

- A cover that filled completely could come out as 0.9999999999999999 filled, through rounding. It was then recorded as ending with the 300-second fill window, so its exit time was up to five minutes late and a following event could be skipped as overlapping. About 3% of trades had a late exit. Fill prices were right.
- The order of events in the same second on one asset was undefined. They now go in event-id order.

The mean net result moved from -16.56 to -16.40 bps and the trade count from 27,397 to 27,519. The chosen exit (25%) and the conclusion are the same. Most of the change is one AVAX trade in the crash of 10 Oct 2025, worth about 44% after costs on the engine, which the late exit time of an earlier trade had wrongly skipped.
