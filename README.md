# Stop-Loss Cascades

An Ionate Technologies research project: a historical study of stop-loss and liquidation cascades at widely watched price levels in Binance USD-M perpetual futures.

> **Research-only notice.** This is historical research only. There is no live or paper trading, no order-placement code and no exchange API keys in this repository. It publishes no current levels, live signals or buy/sell guidance. Nothing here is financial advice.

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pre-commit install
uv run ruff check .
uv run pytest
```

## Licences

- Code: Apache-2.0, see [LICENSE](LICENSE).
- Datasets, results, figures and the write-up: CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA).
