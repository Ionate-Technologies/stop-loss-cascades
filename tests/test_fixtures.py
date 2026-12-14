"""Sanity checks on the synthetic cascade tape."""

import polars as pl

LEVEL = 100.00
BREAK_PRICE = LEVEL * (1 - 0.0005)  # 99.95


def test_tape_loads_with_aggtrades_schema(synthetic_tape: pl.DataFrame) -> None:
    assert synthetic_tape.columns == [
        "agg_trade_id",
        "price",
        "quantity",
        "first_trade_id",
        "last_trade_id",
        "transact_time",
        "is_buyer_maker",
    ]
    assert 40 <= synthetic_tape.height <= 60


def test_ids_increase_and_time_does_not_go_backwards(synthetic_tape: pl.DataFrame) -> None:
    assert synthetic_tape["agg_trade_id"].diff().drop_nulls().gt(0).all()
    assert synthetic_tape["transact_time"].diff().drop_nulls().ge(0).all()


def test_down_break_through_level_exists(synthetic_tape: pl.DataFrame) -> None:
    above = synthetic_tape.filter(pl.col("price") > LEVEL)
    assert above.height > 0
    first_break = synthetic_tape.filter(pl.col("price") <= BREAK_PRICE + 1e-9).row(0, named=True)
    assert first_break["transact_time"] > above["transact_time"].min()
    assert synthetic_tape["price"].min() < 99.5
