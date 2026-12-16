# How to read the Stage 4 results

Hand-written companion to the generated [README.md](README.md). Development period only (1 Jan 2022 - 31 May 2026); the holdout was not read. The two criteria were fixed in `docs/decisions.md` before the tests ran. Everything under "exploratory" was chosen after seeing the results and decides nothing; it comes from `scripts/predictability_checks.py` and is in [exploratory.csv](exploratory.csv).

## RQ2 is met: the outcome of a break is partly predictable

LightGBM separates cascades from reversals with an average test AUC of 0.643, above 0.55 in every fold, and leads the volatility-and-time model by 0.045 (95% CI 0.034 to 0.055). Volatility and time of day alone already reach 0.598, so most of the distance from 0.5 is not about the break itself.

Exploratory checks on where it comes from:

- **The label has a head start.** It counts the move from the level, so a break that begins far beyond the level is partly decided already: of the 1,122 events that start more than 0.5 sigma past it, none can be a reversal. The result does not depend on this. With both labels counted from the break price the AUC is 0.620 and the lead 0.056.
- **Past returns matter most.** Without them the lead halves to 0.023. Removing the volume, open-interest or level fields changes little (lead 0.040 to 0.046).

## Predictable does not mean tradable

Exploratory, on the test folds: trading with the break and holding for 60 minutes, sorted into fifths by predicted probability. The fifths do order the gross return, but one day distorts them. Without 10 Oct 2025, the top fifth earns 8.7 bps before costs and loses 5.6 after them (95% CI -10.4 to -0.1), and the other four lose more. With that day included the top fifth shows +10.2 bps net, with an interval from -9.5 to 44.6.

The bottom fifth loses 14.9 bps gross without that day. Trading against those breaks was not tested; the gross amount is smaller than the cost of about 21 bps in that group.

This fits the Stage 2 outcome: there is an effect, and it is smaller than the cost of trading it. The framing set by the gate stands.

## H2 is supported by its criterion, but not as evidence of forced flow driving the move

The correlation between the open-interest drop and the 60-minute continuation is +0.049 (95% CI 0.037 to 0.061). It passes, and it is very small: the median continuation is 0.92 sigma in the fifth with the largest drops and 0.81 in the fifth with the smallest. In AVAX the interval includes zero.

Exploratory: the open-interest reading covers a 5-minute interval that ends up to 5 minutes after the break, so it overlaps the move it is compared with.

| Continuation in sigma | Open-interest drop | Peak volume z-score |
|---|---|---|
| In the first 5 minutes | +0.151 | +0.306 |
| Added between 5 and 60 minutes | -0.084 | -0.106 |

All of the positive link is in the first 5 minutes. After that it turns negative, in part because a large early move is harder to extend. Positions close while price moves; the data does not show that a larger drop leads to a longer move afterwards. The write-up should say that H2 passed and that it describes the same few minutes rather than predicting the rest of the hour.

## The environment

`CascadeEnv` passes Gymnasium's `check_env`. On one core of the data instance it runs 14,000 to 32,000 random steps a second hardened (the first pass reads the trades from disk) and 56,000 naive, resets included, against a target of 3,000.

The cache holds 33,002 episodes and 1.43 billion trades in 31 GB. Training processes share one copy in memory, so the Stage 5 instance should have 64 GB; with less, steps wait on the disk.
