# Release checklist

Public release is due by 31 January 2027. Complete every item before the repository or the dataset is made public.

## Freeze

- [ ] Code and configs are frozen
- [ ] Release candidate is tagged
- [ ] Holdout run once on Jun - Nov 2026
- [ ] Holdout results committed unedited in `reports/holdout/`, with the run's commit hash

## Results

- [ ] Every RQ (RQ1-RQ4) is reported, pass or fail
- [ ] Robustness tables are complete (regime, asset, level type, direction)
- [ ] Deflated Sharpe Ratio is reported with the number of configurations tried
- [ ] Run registry (`runs/registry.parquet`) is complete: config, seed, fold and git commit for every run

## Reproducibility

- [ ] A fresh clone reproduces the Stage 2 tables from the scripts
- [ ] Manifests (file hash, row count, build commit) are published

## Licences and notices

- [ ] `LICENSE` (Apache-2.0) is present
- [ ] `LICENSE-DATA` (CC BY 4.0) is present
- [ ] Research-only notice is in the README, the case study and the dataset card
- [ ] Dataset card is written

## Scope audit

- [ ] No order-placement code
- [ ] No exchange API keys
- [ ] No current levels, live signals or buy/sell guidance
- [ ] No raw Binance data in the repository or the dataset
- [ ] No secrets anywhere in the git history

## Publication

- [ ] Hugging Face dataset is public
- [ ] GitHub repository is public
- [ ] Case study is published
- [ ] YouTube video is published
- [ ] X and LinkedIn posts are drafted and reviewed before publishing
