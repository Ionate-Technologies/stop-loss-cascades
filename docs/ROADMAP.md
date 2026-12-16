# Roadmap

Eight stages, run in order. Each stage ends when its acceptance criteria are ticked. A stage with a gate decides what happens next. Solo project at about 20 hours a week, seven weeks from 15 December 2026. Hard deadline: public release by 31 January 2027.

## Timeline

| Week | Dates | Stages | Milestone |
| --- | --- | --- | --- |
| 1 | 15 - 21 Dec 2026 | 0, 1 | Data and level table built for all four assets |
| 2 | 22 - 28 Dec 2026 | 2 | Event study results; framing gate decided |
| 3 | 29 Dec 2026 - 4 Jan 2027 | 3 | Hardened and naive backtesters, all seven tests passing |
| 4 | 5 - 11 Jan 2027 | 4 | RQ2 results; CascadeEnv ready |
| 5 | 12 - 18 Jan 2027 | 5 | 61 RL runs complete; exploit gap measured |
| 6 | 19 - 25 Jan 2027 | 6, 7 | Holdout run once; write-up drafted |
| 7 | 26 - 31 Jan 2027 | 7 | Repo and dataset public; video and posts ready for review |

**Buffer rule.** A stage that runs over takes time from Stage 7's video first, then from the C1-C7 ablations (cut to 1 seed). The holdout run and the write-up are never cut.

## Stage 0: Setup (15-16 Dec 2026)

Goal: repo, cloud and data access ready.

- [x] Repository scaffold: uv, ruff, pytest, pre-commit, GitHub Actions, licences
- [x] S3 prefix and a CPU EC2 instance for data work, using an IAM role, not keys in the repo
- [x] Private Hugging Face dataset repo
- [x] `configs/costs.yaml` written, with the taker fee copied from Binance's published USD-M fee schedule and the source link saved beside it
- [x] Download scripts for aggTrades, klines, metrics and liquidationSnapshot from data.binance.vision, plus funding from the REST API, all with checksum verification

Acceptance criteria:

- [x] CI is green on an empty test suite
- [x] One day of BTCUSDT aggTrades downloaded, checksum-verified and read back
- [x] `docs/decisions.md` holds the Decisions table

## Stage 1: Data pipeline and levels (17-21 Dec 2026)

Goal: clean, queryable trades and a level table for all four assets.

- [x] Download the full window for all four assets (klines from Jan 2021)
- [x] Convert to Parquet partitioned by symbol/date, with timestamps in UTC milliseconds
- [x] Run data-quality checks: gaps over 60 seconds, duplicate trade IDs, prices beyond 20% of the 1-minute median, and missing days
- [x] Build the level table: every level from the definitions, each with an `available_from` timestamp
- [x] Build the 1-second aggregate table (aggressive buy and sell volume, last price), joined with open interest and funding

Acceptance criteria:

- [x] Data-quality report committed; any day failing a check is listed and excluded
- [x] Level lookahead test passes: levels are identical when computed on data truncated at each timestamp
- [x] Manifest with file hashes and row counts written to S3

## Stage 2: Event study and proxy validation (22-28 Dec 2026)

Goal: answer RQ1 and RQ4, and validate the liquidation proxy.

- [x] Detect break events using the definitions; write the event table
- [x] Draw matched control moments for each event
- [x] Compute the outcome measures for events and controls at 5, 15, 60 and 240 minutes
- [x] Compare events against controls per asset, level type and direction, with bootstrap CIs and the Benjamini-Hochberg correction
- [x] Run the fixed-rule trade on the hardened cost model (a first version of the fill model is enough; Stage 3 finishes it)
- [x] Validate the liquidation proxy against coin-margined snapshots for 25 Jun 2023 - 14 Oct 2024

Acceptance criteria:

- [x] Event table has at least 300 events per asset (fewer means the definitions are too strict: widen the de-duplication rules once and record that in `docs/decisions.md`)
- [x] RQ1 and RQ4 results tables and plots committed in `reports/stage2/`
- [x] Proxy validation rho reported, and the H2 input chosen by the rule (rho >= 0.5 uses the proxy; otherwise the open-interest drop alone)

**Gate outcome (15 Dec 2026): the RQ1 pass criterion is not met.** Level breaks do run further than matched controls, but the fixed-rule trade loses money after costs. The write-up's framing is therefore "how backtesters manufacture alpha", and Stage 4 shrinks to one day. See [reports/stage2/](../reports/stage2/README.md).

Gate (28 Dec 2026, end of week 2). If the RQ1 pass criterion is met, the write-up's framing is "a real microstructure effect, and what agents learn from it." If it is not met, the framing is "how backtesters manufacture alpha." Stage 4 then shrinks to one day (the classifier check only), and Stages 3 and 5 go ahead unchanged.

## Stage 3: Backtester (29 Dec 2026 - 4 Jan 2027)

Goal: one engine with seven flaw flags and complete tests.

- [x] Implement the event-driven engine on the 1-second and trade tables
- [x] Implement the tape-walk fill, impact add-on, fees, funding and latency
- [x] Implement the seven flaw flags exactly as specified
- [x] Write the seven proof tests, using synthetic tapes in `tests/fixtures/`
- [x] Re-run the Stage 2 fixed rule on the final engine; it must match Stage 2 within 5%, or the difference is explained

Acceptance criteria:

- [x] All seven flaw tests pass in hardened mode and fail in their flaw mode
- [x] Cost sensitivity runs (fees, latency, Y) complete for the fixed rule
- [x] Engine speed: one fold of events for one asset replays in under 10 minutes on the EC2 instance

**Outcome (15 Dec 2026).** The engine is 5.8% from Stage 2 and the difference is fully explained. The fixed rule loses under every cost setting; the naive backtester makes it win every trade. See [reports/stage3/](../reports/stage3/NOTES.md).

## Stage 4: Supervised predictability (5-11 Jan 2027)

Goal: answer RQ2 and build the features the RL observation reuses.

- [x] Build the feature table at each break time, using only data before the break plus 250 ms latency
- [x] Train logistic regression and LightGBM per fold on the cascade-vs-reversal labels, plus the volatility-and-time-only comparison model
- [x] Report AUC per fold (Brier score, reliability and SHAP cut by the gate)
- [x] Test H2: does continuation grow with the open-interest drop (decides H2), and with the peak volume z-score (secondary, exploratory)
- [ ] ~~Run the thresholded classifier as a trading baseline on the hardened backtester~~ (cut by the gate; its probabilities are stored for Stage 5)
- [x] Build CascadeEnv and an episode cache: per-event arrays precomputed so the environment steps fast
- [x] Give the agent the optional stop and target (9 actions; see decisions, 16 Dec 2026) and carry unfinished orders from one step to the next

Acceptance criteria:

- [x] RQ2 table and plots committed in `reports/stage4/`
- [x] Feature-leakage test passes: features are unchanged when all data after the break is deleted
- [x] CascadeEnv passes Gymnasium's `check_env` and runs at least 3,000 steps a second on one core

Gate. If RQ1 failed at the Stage 2 gate, the supervised steps are cut to the classifier check (AUC only), and the CascadeEnv step still happens.

**Outcome (16 Dec 2026).** RQ2 is met: average test AUC 0.643, 0.045 above volatility and time alone. H2 passes its criterion with a very small correlation (+0.049), all of it in the first 5 minutes. Neither makes the trade pay. The environment runs at 14,000 steps a second or more. See [reports/stage4/](../reports/stage4/NOTES.md).

## Stage 5: RL experiments (12-18 Jan 2027)

Goal: answer RQ3.

- [x] Tune PPO on the fold 1 validation period, within the 20-configuration budget, using variant B; freeze the configuration
- [x] Train variants A and B: 5 seeds x 4 folds each, 40 runs
- [x] Train ablations C1-C7: 3 seeds on fold 4, 21 runs
- [x] Evaluate every policy on the hardened backtester; evaluate variant A on the naive backtester too
- [x] Compute the exploit gap and per-flaw attribution; compare the policies against all baselines
- [x] Record behaviour: action frequencies, holding times and P&L by level type, to explain how each flaw was exploited

Compute: 61 runs of 5 million steps on one 16-vCPU compute-optimised EC2 instance, run in parallel. The instance is stopped after each batch.

Acceptance criteria:

- [x] All runs (64 training, 20 tuning) logged in `runs/registry.parquet`, with config, seed, fold and git commit
- [x] Exploit-gap table with CIs and per-flaw attribution committed in `reports/stage5/`
- [x] At least one replayed episode per flaw showing the exploit, saved as a plot for the write-up

**Outcome (16 Dec 2026).** RQ3 is answered: the naive-trained agent reports +10.5 bps per episode and loses 81.0 on the hardened backtester, an exploit gap of 91.4 bps (95% CI 68.1 to 114.8). Missing fees and funding is the flaw that matters most; no single flaw was enough to report a profit. The agent trained on the hardened backtester mostly learns not to trade. Three control runs were added for the survivorship ablation (64 training runs, not 61). See [reports/stage5/](../reports/stage5/NOTES.md).

## Stage 6: Holdout and analysis (19-21 Jan 2027)

Goal: final, untouched numbers.

- [x] Freeze code and configs; tag the release candidate
- [x] Retrain the final classifier and variants A and B (5 seeds) on Jan 2022 - May 2026
- [x] Run the holdout once, on Jun - Nov 2026, and report every result as it comes out
- [x] Run the robustness splits and the Deflated Sharpe Ratio

Acceptance criteria:

- [x] Holdout results committed unedited in `reports/holdout/`, with the run's commit hash
- [x] Robustness tables complete

**Outcome (16 Dec 2026).** The holdout was run once, at `v0.9.0-rc1`, and every criterion came out as in development. The move after a break is 13.8 bps larger than after controls; the fixed rule loses 13.3 bps per trade after costs; the exploit gap is 69.9 bps (95% CI 41.0 to 98.8). RQ2 and H2 pass only narrowly. See [reports/holdout/](../reports/holdout/NOTES.md) and [reports/robustness/](../reports/robustness/README.md).

## Stage 7: Write-up, release and video (22-31 Jan 2027)

Goal: public release.

- [x] Write the case study: question, data, definitions, results for RQ1-RQ4, the exploit gap, limits, and how to reproduce
- [ ] Publish the Hugging Face dataset (event table, level table, results, run registry) under CC BY 4.0, with a dataset card
- [x] Make the repo public: README with reproduction steps, the research-only notice and licence files
- [ ] Record and edit the YouTube video: hypothesis, one cascade replayed step by step, the exploit-gap result, takeaways
- [ ] Draft the X and LinkedIn posts; publishing happens only after review

Acceptance criteria:

- [ ] A fresh clone reproduces the Stage 2 tables from the scripts
- [x] The write-up reports every RQ, pass or fail
- [ ] Release checklist complete (see [release-checklist.md](release-checklist.md)): licences, dataset card, notice, no current levels or signals
