# Decisions

Any change to a fixed decision or fixed parameter is logged in the change log below with its date and reason.

## Fixed decisions

| Area | Decision | Reason |
| --- | --- | --- |
| Purpose | Historical research only; no live or paper trading | Avoids capital risk and signal-publishing concerns |
| Team | Solo, about 20 hours a week | Fits a 7-week plan |
| Data budget | Free data only (Binance public archive and REST API) | Phase 1 does not need paid L2 data |
| Liquidations | Proxy built from trades and open interest, validated against Binance liquidation snapshots of the matching coin-margined perpetuals for 25 Jun 2023 - 14 Oct 2024 (changed 2026-12-15, see change log) | The free archive holds snapshots for coin-margined contracts only |
| Order book | Not used; slippage modelled from trades | No free L2 history |
| Assets | BTCUSDT, ETHUSDT, SOLUSDT, AVAXUSDT perpetuals | Two deep markets, one mid, one thinner for RQ4 |
| Window | 1 Jan 2022 - 30 Nov 2026; holdout 1 Jun - 30 Nov 2026 | Covers the 2022 crash, the 2023 range and the 2024-25 trend |
| RL stack | Stable-Baselines3 PPO on a Gymnasium environment | Standard, well-tested baseline |
| Compute | AWS EC2 for data processing, backtests and RL runs | Ionate's AWS setup and Activate credits |
| Storage | S3 for working data; Hugging Face for released assets | Private while working, public at release |
| Repo | stop-loss-cascades | n/a |
| Licences | Code Apache-2.0; datasets, results and write-up CC BY 4.0 | Ionate's open-source convention |
| Release | Case study + repo + YouTube video; no paper submission | Matches noisefloor's format |

## Fixed parameters

| Group | Parameters | Config file |
| --- | --- | --- |
| Assets and survivorship universe | The four perpetuals; the 20 largest USD-M perpetuals by volume on 1 Jan 2022, including delisted (supplementary, RQ3 only) | `configs/assets.yaml` |
| Levels | PDH/PDL, PWH/PWL, 52-week high/low, swing high/low (4h bar, 5 bars each side), round numbers (1,000 BTC, 100 ETH, 10 SOL, 1 AVAX); each level has an `available_from` timestamp | `configs/levels.yaml` |
| Event rules | Break at 0.05% beyond the level after price traded on the other side within 60 minutes; one event per level per day; 30-minute cooldown; levels within 0.1% merge | `configs/events.yaml` |
| Horizons | Primary 60 minutes; sensitivity 5, 15 and 240 minutes | `configs/events.yaml` |
| Labels | Cascade: C >= 1.0 sigma and price still beyond the level at the horizon. Reversal: price back through the level within 15 minutes and C < 0.5 sigma. Everything else is ambiguous | `configs/events.yaml` |
| Controls | Up to 5 per event: same asset, hour of day and sigma tercile; same-size 60-minute price move; no level within 0.5% | `configs/events.yaml` |
| Hardened backtester | $100,000 reference notional, maximum position 1x, one position per asset; taker fees of 5 bps per fill (Binance USD-M base tier); 250 ms latency; tape-walk fill with 10% participation cap; square-root impact with Y = 1.0; actual funding | `configs/costs.yaml` |
| Cost sensitivities | Fee x 0.5 and x 2; latency 100 and 500 ms; Y = 0.5 and 2.0 | `configs/costs.yaml` |
| Seven flaw flags | `lookahead_levels`, `fill_at_touch`, `no_size_slippage`, `no_costs`, `bar_close_exec`, `survivorship`, `optimistic_intrabar`; naive = all on, hardened = all off | `configs/variants/*.yaml` |
| Liquidation proxy | Peak 1-second aggressive-volume z-score (24-hour baseline) in the 60 seconds after the break, counted only if open interest fell over the 5-minute interval; validated by Spearman rho against snapshots; rho >= 0.5 uses the proxy, otherwise the open-interest drop alone | `configs/events.yaml` |
| RL environment | One break event per episode, 60 minutes in 15-second steps (240 steps); 25-value observation; discrete target position (flat, short 50%, short 100%, long 50%, long 100%); reward is the per-step equity change in bp minus 0.5 x drawdown increase | `configs/ppo.yaml` |
| PPO hyperparameters | MLP 2 x 256; learning rate 3e-4; n_steps 2,048; batch size 256; gamma 0.99; GAE lambda 0.95; entropy coefficient 0.01; 5 million steps per run; 20 tuning configurations on the validation part of fold 1 only, then frozen | `configs/ppo.yaml` |
| Training variants | A: naive (5 seeds, 4 folds); B: hardened (5 seeds, 4 folds); C1-C7: hardened plus one flaw (3 seeds, fold 4 only) | `configs/variants/*.yaml` |
| Folds | Expanding window, 1-day embargo. Fold 1: train Jan 2022 - Dec 2023, test Jan - Jun 2024. Fold 2: to Jun 2024, test Jul - Dec 2024. Fold 3: to Dec 2024, test Jan - Jun 2025. Fold 4: to Jun 2025, test Jul 2025 - May 2026. Holdout: train Jan 2022 - May 2026, test Jun - Nov 2026, run once | `configs/folds.yaml` |
| Statistics | 95% day-block bootstrap CIs (10,000 resamples); Benjamini-Hochberg at 10% across the asset x level type x direction grid; run registry and Deflated Sharpe Ratio | `configs/folds.yaml` |

## Change log

The entries dated 2026-12-14 are interpretations made while setting up the repository, where the plan was ambiguous or silent.

| Date | Decision | Change | Reason |
| --- | --- | --- | --- |
| 2026-12-14 | RL observation size | Fixed at 25 values. Asset identity is not an input. | The plan says "about 30", but its enumerated list sums to 25. |
| 2026-12-14 | Level-type slots in the observation | Multi-hot rather than one-hot. | A merged event carries every level type involved. |
| 2026-12-14 | Survivorship universe | The 20 largest USD-M perpetuals by volume on 1 Jan 2022 (including delisted) is left undefined (`null` in `configs/assets.yaml`) until Stage 3. Until then the C6 ablation has no effect on the four main assets. | The list needs the archive file listing, which is built in Stage 3. |
| 2026-12-14 | Fold 1 tuning | Tuning uses Jul - Dec 2023 as validation; the final fold-1 model refits on Jan 2022 - Dec 2023. | The plan does not say whether the validation period is returned to training. |
| 2026-12-14 | Embargo | The 1-day embargo is taken off the end of each training window, so test windows stay exactly as written. | The plan does not say which side of the boundary loses the day. |
| 2026-12-14 | De-duplication | "One event per level per day" uses the UTC calendar day. A level is identified by asset, type, side and price. The 30-minute cooldown therefore only binds across UTC midnight for persistent levels. | The plan does not define the day or the level identity. |
| 2026-12-14 | Break rule | The "price on the other side within the previous 60 minutes" condition only counts trades at or after the level's `available_from`. | Keeps the rule free of lookahead. |
| 2026-12-14 | Tooling | Dataframes use polars with pyarrow. PyTorch is pinned to CPU-only wheels. | No GPU is needed for an MLP policy, and CPU wheels avoid multi-gigabyte installs. |
| 2026-12-14 | Working storage | Private S3 bucket in us-east-2 (same region as the EC2 instances), bucket name supplied via `SLC_S3_BUCKET`. Released datasets go to the Hugging Face dataset repo `Ionate-Technologies/stop-loss-cascades`. | The plan leaves the bucket and region unnamed. Same-region transfer avoids egress cost. |
| 2026-12-15 | Taker fee | 5 bps (0.0500%) of notional per fill, from the Regular User row of Binance's [USD-M futures fee schedule](https://www.binance.com/en/fee/futureFee). Read from the page on 2026-12-15 (maker 0.0200%, taker 0.0500%). No BNB, referral or VIP discount is applied. One rate is used for the whole 2022 - 2026 window. | The plan fixes the base tier. Ignoring discounts makes costs conservative, and the fee sensitivity runs (0.5x and 2x) cover fee changes over the window. |
| 2026-12-15 | Liquidation-proxy validation | Validated on BTCUSD_PERP, ETHUSD_PERP, SOLUSD_PERP and AVAXUSD_PERP over 25 Jun 2023 - 14 Oct 2024, in place of USD-M snapshots for Jan 2022 - Mar 2024. The rho >= 0.5 rule and the open-interest-drop fallback are unchanged. | The archive has no USD-M liquidation snapshots; it publishes them for coin-margined contracts only, for that period. The result is indirect evidence for the USD-M proxy, and the write-up says so. |
| 2026-12-15 | Parquet layout | Trades and the 1-second table are partitioned by symbol/date. Klines and metrics are one file per symbol-month. | Klines and metrics are small and always read whole; daily files would only add thousands of tiny objects. |
| 2026-12-15 | 1-second table | Dense: every second has a row, with zero volume and the last price carried forward when no trade printed. Open interest is carried forward for at most 15 minutes after its 5-minute stamp. | The 24-hour z-score needs the empty seconds. The cap stops a reading from before a metrics outage being treated as current. |
| 2026-12-15 | Gap check at day edges | A day is also flagged when more than 60 seconds pass between the previous day's last trade and its first trade, or between its last trade and midnight. | The plan defines the gap check but not how it treats the day boundary. |
| 2026-12-15 | Price-outlier check | A trade is compared with the median trade price of its own UTC minute. Skipped trade IDs are recorded but do not exclude a day. | The plan says "1-minute median" without fixing the window, and lists duplicate IDs, not missing ones, as a check. |
| 2026-12-15 | Round-number levels | The set is fixed as multiples 1 to 1,000 of the asset's step, listed as both a high and a low, and does not depend on any price data. | "Always available" cannot hold if the set is drawn from the price range the data later reaches; that would leak the future range. |
| 2026-12-15 | Swing levels | The bar's high (low) must be strictly above (below) each of the 5 bars on either side, and all 11 bars must exist. A swing level has no fixed expiry; how long it stays watched is set in Stage 2. | The plan does not say how ties, missing bars or expiry are handled. |
| 2026-12-15 | Level availability when klines are missing | A day, week or 4h bar counts as closed only once a kline closes at or after its last millisecond; the level is available from that kline's close. With a complete tape this is exactly the plan's time. A period also needs klines from its start. | Keeps the lookahead rule exact when minutes are missing at a boundary. |
| 2026-12-15 | Level table columns | Adds `valid_until`: previous-day and 52-week levels are watched for one day, previous-week levels for one week. | The event detector needs to know which levels are current, not every level ever published. |
| 2026-12-15 | Repeated trades in the archive | Rows the archive repeats are removed before the checks, keeping the first copy: rows identical in every column, and rows at the start of a day whose ID is at or below the previous day's last ID. Two rows sharing an ID but differing in content are not touched and still fail the duplicate check. | The archive repeats large blocks of trades on 11-13 Sep 2022. Removing exact repeats loses no information and keeps three days per asset in the study. Raw files are unchanged. |
| 2026-12-15 | AVAXUSDT on 10 Oct 2025 | Kept although 1,961 trades were more than 20% from their minute's median. Exceptions are listed by symbol, day and check in `configs/assets.yaml`. | The prices are a real crash, the kind of event the study is about, not bad data. |
| 2026-12-15 | Gap rule on the validation contracts | A silence of more than 60 seconds does not exclude a day for the coin-margined contracts. The other checks still apply. | They trade thinly, so quiet minutes are normal; the rule flagged 26% to 93% of their days. |
| 2026-12-15 | Stage 2 period | The event study reads 1 Jan 2022 - 31 May 2026 only. The commands refuse a later end date, and an event whose 240-minute horizon would run into June 2026 has no 240-minute outcome. | The holdout must stay unread until Stage 6. |
| 2026-12-15 | Break detection resolution | Breaks are found on the 1-second table, using each second's highest and lowest trade print. A break is timed at the second the breaking trade printed. Lows are tested for down-breaks and highs for up-breaks. | A print-level rule at 1-second timing; it keeps detection, outcomes and controls on one table. |
| 2026-12-15 | Swing level lifetime | A swing level is watched for 7 days after it becomes available. | The plan gives swing levels no expiry. Seven days matches the longest calendar-bound level, the previous week's. |
| 2026-12-15 | Merging close levels | Breaks on the same day and in the same direction are chained by price: neighbours within 0.1% join one event, timed at the earliest break and priced at the level that broke first. | The plan gives the 0.1% rule but not how the merged event is timed or priced. |
| 2026-12-15 | Events near unusable data | An event is dropped if the hour before it or its 60-minute horizon touches a missing or excluded day. Other horizons are left empty where they do. | Outcomes and sigma would otherwise be computed across a hole. |
| 2026-12-15 | Continuation in the event-versus-control comparison | Reported two ways. From the level (the plan's measure) it is at least 5 bps for every event by construction, because a break is counted only 0.05% beyond the level. RQ1 therefore compares continuation measured from the price at the moment itself: the break threshold for an event, the last price for a control. | Otherwise events would start 5 bps ahead of their controls. |
| 2026-12-15 | Reversal label | "Trades back through the level" means a print at or beyond the level within 15 minutes of the break. The continuation in both labels is the 60-minute one. | The plan does not say which horizon's continuation the labels use. |
| 2026-12-15 | Matched controls | Candidates are the minute boundaries of usable days. "Same size move" is the same direction and within 20% of the event's 60-minute move, or 5 bps if wider. Sigma terciles use cut points from the asset's own events. A candidate within an hour of any event on the asset is not used. A candidate may serve several events. Draws are seeded. | The plan lists the matching criteria without tolerances. |
| 2026-12-15 | Fixed-rule trade | Short a down-break (long an up-break) with the full reference account. Cover when price has given back a share r of the continuation so far, or at 60 minutes. r is chosen from 0.25, 0.5, 0.75, 1.0 or "hold" by mean net return on fold 1's training period (2022-2023) only. An event that starts while the asset's previous trade is open is skipped. | The plan names the rule and its one parameter but not the grid or the exit mechanics. |
| 2026-12-15 | First version of the cost model | Orders start filling in the second after the signal (at least the 250 ms latency). The tape walk runs per second: at most 10% of that second's same-side aggressive volume, at that side's average price. An order not filled within 300 seconds is cut off; an unfilled cover is closed at the last price. Impact uses the event's sigma scaled to 24 hours and the volume of the previous 24 hours. | The plan allows a first version in Stage 2; Stage 3 replaces it with the trade-by-trade model. |
| 2026-12-15 | Proxy validation statistic | The proxy is computed for every 5-minute window and both sides: the peak z-score of aggressive sell (buy) volume in the window, counted only when open interest fell, against the quantity of long (short) liquidations in it. Rho is the average of the four contracts' correlations, weighted by windows. Days with no snapshot file are left out. Identical snapshot rows are counted once. | The plan defines the proxy at a break but validates it over all windows, and does not say how several contracts combine. |
| 2026-12-15 | RQ1 and RQ4 headline numbers | RQ1's criterion is judged on all four assets and both directions pooled, at 60 minutes. RQ4's effect size is the event median minus the control median, each divided by its own sigma. | The plan does not say how assets pool, and bps are not comparable across assets of different volatility. |
| 2026-12-15 | H2 input | H2 uses the open-interest drop alone. | The proxy's rank correlation with coin-margined liquidations is 0.07, below the 0.5 threshold set in advance. The open-interest drop alone correlates even less (0.01 to 0.03); the write-up states both. |
| 2026-12-15 | Stage 2 gate | The RQ1 pass criterion is not met: continuation exceeds matched controls (20.5 bps, CI 18.5 to 22.6) but the fixed-rule trade loses 16.6 bps per trade after costs. The write-up's framing is "how backtesters manufacture alpha"; Stage 4 shrinks to one day; Stages 3 and 5 are unchanged. | The gate rule fixed in the plan. |
