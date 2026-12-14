# Scripts

`slc.py` runs the stage commands: `uv run python scripts/slc.py --help`, or `uv run slc --help`.

| Command | Stage | Purpose |
| --- | --- | --- |
| `download` | 0-1 | Download Binance public data with checksum verification |
| `build-levels` | 1 | Build the level table |
| `detect-events` | 2 | Detect break events and draw matched controls |
| `validate-proxy` | 2 | Validate the liquidation proxy against snapshots |
| `backtest` | 3 | Run the naive, hardened or single-flaw backtester |
| `train-classifier` | 4 | Train the cascade-vs-reversal classifier |
| `train-rl` | 5 | Train a PPO policy |
| `evaluate` | 5 | Evaluate policies and compute the exploit gap |
| `holdout` | 6 | Run the locked holdout once (needs `--confirm-frozen` and a clean git tree) |
| `report` | 7 | Build report tables and plots |

Every command is currently a stub that raises `NotImplementedError`.
