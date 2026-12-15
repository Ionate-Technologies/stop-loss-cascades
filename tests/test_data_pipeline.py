"""Offline tests for Stage 1: Parquet conversion, 1-second table, checks and manifest."""

import io
import zipfile
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from botocore.exceptions import ClientError
from typer.testing import CliRunner

from stop_loss_cascades.cli import app
from stop_loss_cascades.data import parquet, pipeline, quality, storage
from stop_loss_cascades.data.download import Market

runner = CliRunner()
DAY1 = date(2024, 1, 1)
DAY2 = date(2024, 1, 2)
T0 = 1_704_067_200_000  # 2024-01-01T00:00:00Z
DAY_MS = 86_400_000
HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"


def zip_bytes(member: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, text)
    return buffer.getvalue()


def write_zip(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zip_bytes(path.stem + ".csv", text))
    return path


def trade_rows(rows: list[tuple[int, float, float, int, bool]]) -> str:
    """CSV lines for (id, price, qty, ts_ms, is_buyer_maker) tuples."""
    return "\n".join(
        f"{i},{price},{qty},{i},{i},{ts},{'true' if maker else 'false'}"
        for i, price, qty, ts, maker in rows
    )


def trades_frame(rows: list[tuple[int, float, float, int, bool]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "agg_trade_id": [r[0] for r in rows],
            "price": [r[1] for r in rows],
            "qty": [r[2] for r in rows],
            "first_trade_id": [r[0] for r in rows],
            "last_trade_id": [r[0] for r in rows],
            "ts_ms": [r[3] for r in rows],
            "is_buyer_maker": [r[4] for r in rows],
        },
        schema=parquet.AGG_TRADES_SCHEMA,
    )


TWO_DAYS = [
    (1, 100.0, 1.0, T0 + 500, False),
    (2, 100.5, 2.0, T0 + 900, True),
    (3, 101.0, 4.0, T0 + 2_100, False),
    (4, 102.0, 1.5, T0 + DAY_MS + 100, True),
    (5, 103.0, 0.5, T0 + DAY_MS + 1_200, False),
]


# ------------------------------------------------------------------- conversion


@pytest.mark.parametrize("with_header", [True, False])
def test_split_agg_trades_by_utc_date(tmp_path, with_header):
    text = trade_rows(TWO_DAYS) + "\n"
    zip_path = write_zip(tmp_path / "t.zip", f"{HEADER}\n{text}" if with_header else text)
    files = parquet.split_agg_trades_zip(zip_path, tmp_path / "out")
    assert list(files) == [DAY1, DAY2]
    assert files[DAY1] == tmp_path / "out" / "date=2024-01-01" / "part.parquet"
    first, second = (pl.read_parquet(path) for path in files.values())
    assert first.schema == parquet.AGG_TRADES_SCHEMA
    assert first["agg_trade_id"].to_list() == [1, 2, 3]
    assert second["agg_trade_id"].to_list() == [4, 5]
    assert second["is_buyer_maker"].to_list() == [True, False]


def test_split_rejects_timestamps_that_are_not_milliseconds(tmp_path):
    text = trade_rows([(1, 100.0, 1.0, T0 * 1000, False)]) + "\n"
    with pytest.raises(ValueError, match="epoch milliseconds"):
        parquet.split_agg_trades_zip(write_zip(tmp_path / "t.zip", text), tmp_path / "out")


def test_read_klines_zip_with_and_without_header(tmp_path):
    header = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
        "taker_buy_volume,taker_buy_quote_volume,ignore"
    )
    row = f"{T0},100.0,101.0,99.0,100.5,12.5,{T0 + 59_999},1250.0,7,6.0,600.0,0"
    with_header = parquet.read_klines_zip(write_zip(tmp_path / "a.zip", f"{header}\n{row}\n"))
    without = parquet.read_klines_zip(write_zip(tmp_path / "b.zip", f"{row}\n"))
    assert with_header.equals(without)
    assert with_header.columns == list(parquet.KLINES_COLUMNS)
    assert with_header.row(0)[:7] == (T0, 100.0, 101.0, 99.0, 100.5, 12.5, T0 + 59_999)


def test_read_metrics_zip_parses_utc_time_and_empty_ratios(tmp_path):
    text = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        '2024-01-01 00:05:00,BTCUSDT,11.5,1150.0,"","","",""\n'
        "2024-01-01 00:00:00,BTCUSDT,10.0,1000.0,1.1,1.2,1.3,1.4\n"
    )
    frame = parquet.read_metrics_zip(write_zip(tmp_path / "m.zip", text))
    assert frame.columns == list(parquet.METRICS_COLUMNS)
    assert frame["ts_ms"].to_list() == [T0, T0 + 300_000]  # sorted, UTC
    assert frame["open_interest"].to_list() == [10.0, 11.5]
    assert frame["count_long_short_ratio"].to_list() == [1.3, None]


# -------------------------------------------------------------- 1-second table


def test_one_second_table_is_dense_and_splits_aggressor_sides():
    trades = trades_frame(TWO_DAYS[:3])
    table = parquet.build_one_second_table(trades, None, None, day=DAY1, prev_last_price=99.0)
    assert table.columns == list(parquet.ONE_SECOND_COLUMNS)
    assert table.height == 86_400
    assert table["ts_ms"][0] == T0 and table["ts_ms"][-1] == T0 + DAY_MS - 1000
    # second 0: one taker buy of 1.0 and one taker sell of 2.0; last price 100.5
    first = table.row(0, named=True)
    assert (first["buy_volume"], first["sell_volume"], first["last_price"]) == (1.0, 2.0, 100.5)
    assert (first["buy_notional"], first["sell_notional"]) == (100.0, 201.0)
    assert (first["trade_count"], first["high_price"], first["low_price"]) == (2, 100.5, 100.0)
    empty = table.row(1, named=True)  # an empty second carries the last price only
    assert (empty["buy_volume"], empty["trade_count"], empty["last_price"]) == (0.0, 0, 100.5)
    assert empty["high_price"] is None and empty["low_price"] is None
    third = table.row(2, named=True)
    assert (third["buy_volume"], third["buy_notional"], third["last_price"]) == (4.0, 404.0, 101.0)
    assert table["buy_volume"].sum() == 5.0 and table["sell_volume"].sum() == 2.0
    assert table["open_interest"].null_count() == 86_400
    assert table["funding_rate"].null_count() == 86_400


def test_one_second_table_uses_previous_price_before_the_first_trade():
    trades = trades_frame([(9, 50.0, 1.0, T0 + 5_000, False)])
    with_carry = parquet.build_one_second_table(trades, None, None, day=DAY1, prev_last_price=49.0)
    without = parquet.build_one_second_table(trades, None, None, day=DAY1)
    assert with_carry["last_price"][:6].to_list() == [49.0] * 5 + [50.0]
    assert without["last_price"][:6].to_list() == [None] * 5 + [50.0]


def test_one_second_table_never_sees_later_open_interest_or_funding():
    trades = trades_frame(TWO_DAYS[:3])
    metrics = pl.DataFrame({"ts_ms": [T0 - 300_000, T0 + 300_000], "open_interest": [10.0, 11.0]})
    funding = pl.DataFrame(
        {"funding_time_ms": [T0 - 7, T0 + 8 * 3_600_000 + 4], "funding_rate": [0.0001, 0.0002]}
    )
    table = parquet.build_one_second_table(trades, metrics, funding, day=DAY1)

    def at(offset_ms: int) -> tuple[float | None, float | None]:
        row = table.filter(pl.col("ts_ms") == T0 + offset_ms)
        return row["open_interest"][0], row["funding_rate"][0]

    assert at(0) == (10.0, 0.0001)
    assert at(299_000) == (10.0, 0.0001)  # the 00:05 reading is not visible yet
    assert at(300_000) == (11.0, 0.0001)
    assert at(300_000 + 15 * 60_000) == (11.0, 0.0001)
    assert at(300_000 + 15 * 60_000 + 1000)[0] is None  # too old to carry forward
    assert at(8 * 3_600_000)[1] == 0.0001  # funding stamped 4 ms later is not visible
    assert at(8 * 3_600_000 + 1000)[1] == 0.0002


# --------------------------------------------------------------------- checks


def test_find_gaps_inside_the_day_and_at_both_edges():
    trades = trades_frame(
        [
            (1, 1.0, 1.0, T0 + 10_000, False),
            (2, 1.0, 1.0, T0 + 70_000, False),  # exactly 60 s later: not a gap
            (3, 1.0, 1.0, T0 + 130_001, False),  # 60.001 s later: a gap
        ]
    )
    assert quality.find_gaps(trades)["gap_start_ms"].to_list() == [T0 + 70_000]
    with_edges = quality.find_gaps(trades, prev_last_ts_ms=T0 - 55_000, day_end_ms=T0 + 190_000)
    assert with_edges["gap_seconds"].to_list() == pytest.approx([65.0, 60.001])
    assert quality.find_gaps(trades, day_end_ms=T0 + DAY_MS).height == 2


def test_find_duplicates_and_price_outliers():
    trades = trades_frame(
        [
            (1, 100.0, 1.0, T0, False),
            (2, 100.0, 1.0, T0 + 1, False),
            (2, 100.0, 1.0, T0 + 2, False),
            (3, 121.0, 1.0, T0 + 3, False),  # 21% above the minute median
            (4, 120.0, 1.0, T0 + 4, False),  # exactly 20%: allowed
            (5, 79.0, 1.0, T0 + 5, False),
            (6, 500.0, 1.0, T0 + 60_000, False),  # its own minute, so it is the median
        ]
    )
    assert quality.find_duplicate_trade_ids(trades).to_dicts() == [{"agg_trade_id": 2, "count": 2}]
    outliers = quality.find_price_outliers(trades)
    assert outliers["agg_trade_id"].to_list() == [3, 5]
    assert outliers["minute_median"].to_list() == [100.0, 100.0]


def test_find_missing_days():
    present = [date(2024, 1, 1), date(2024, 1, 3)]
    missing = quality.find_missing_days(present, "X", date(2024, 1, 1), date(2024, 1, 4))
    assert missing == [date(2024, 1, 2), date(2024, 1, 4)]
    with pytest.raises(ValueError):
        quality.find_missing_days([], "X", date(2024, 1, 2), date(2024, 1, 1))


def test_check_day_uses_the_previous_day():
    trades = trades_frame([(10, 5.0, 1.0, T0 + 1_000, False), (12, 5.5, 1.0, T0 + 2_000, True)])
    alone = quality.check_day(trades, "X", DAY1, T0)
    assert alone["gaps_over_60s"] == 1  # silence from the last trade to the end of the day
    assert (alone["duplicate_trade_ids"], alone["missing_agg_trade_ids"]) == (0, 1)
    assert (alone["first_ts_ms"], alone["last_ts_ms"], alone["last_price"]) == (
        T0 + 1_000,
        T0 + 2_000,
        5.5,
    )
    late = quality.DayCarry(last_ts_ms=T0 - 100_000, last_agg_trade_id=10, last_price=4.0)
    carried = quality.check_day(trades, "X", DAY1, T0, late)
    assert carried["gaps_over_60s"] == 2  # plus the silence across midnight
    assert carried["duplicate_trade_ids"] == 1  # id 10 repeats the previous day's last id
    skipped = quality.DayCarry(last_ts_ms=T0 - 1, last_agg_trade_id=7, last_price=4.0)
    assert quality.check_day(trades, "X", DAY1, T0, skipped)["missing_agg_trade_ids"] == 3


def test_day_qualities_and_report(tmp_path):
    rows = [
        quality.check_day(
            trades_frame([(1, 5.0, 1.0, T0 + DAY_MS - 1_000, False)]), "AAA", DAY1, T0
        )
    ]
    rows[0]["gaps_over_60s"] = 0  # a clean day
    outside = dict(rows[0], date=date(2023, 12, 31))  # before the window: ignored
    stats = quality.day_stats_frame([*rows, outside])
    results = quality.day_qualities(stats, {"AAA": (DAY1, DAY2), "BBB": (DAY1, DAY1)})
    assert [(r.symbol, r.day, r.excluded) for r in results] == [
        ("AAA", DAY1, False),
        ("AAA", DAY2, True),
        ("BBB", DAY1, True),
    ]
    report = quality.write_quality_report(results, tmp_path / "q.md", title="Quality")
    text = report.read_text(encoding="utf-8")
    assert "| AAA | 2 | 1 | 1 | 0 | 0 | 0 |" in text
    assert "| BBB | 2024-01-01 | yes |" in text
    csv = pl.read_csv(tmp_path / "q_excluded_days.csv")
    assert csv["symbol"].to_list() == ["AAA", "BBB"]


# ------------------------------------------------------------------- pipeline

RAW_UM = Path("raw") / "futures" / "um"
METRICS_HEADER = (
    "create_time,symbol,sum_open_interest,sum_open_interest_value,"
    "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
    "count_long_short_ratio,sum_taker_long_short_vol_ratio"
)


def make_raw(root: Path) -> None:
    """Raw files for TESTUSDT, January 2024: trades on two days, metrics on one."""
    trades = root / RAW_UM / "monthly" / "aggTrades" / "TESTUSDT" / "TESTUSDT-aggTrades-2024-01.zip"
    write_zip(trades, f"{HEADER}\n{trade_rows(TWO_DAYS)}\n")
    metrics = root / RAW_UM / "daily" / "metrics" / "TESTUSDT" / "TESTUSDT-metrics-2024-01-01.zip"
    write_zip(metrics, f"{METRICS_HEADER}\n2024-01-01 00:00:00,TESTUSDT,10.0,1000.0,1,1,1,1\n")
    funding = root / RAW_UM / "fundingRate" / "TESTUSDT" / "TESTUSDT-fundingRate-x.parquet"
    funding.parent.mkdir(parents=True)
    pl.DataFrame(
        {"symbol": ["TESTUSDT"], "funding_time_ms": [T0 - 1], "funding_rate": [0.0003]}
    ).write_parquet(funding)


def run(*args: str):
    return runner.invoke(app, [*args, "--start", "2024-01-01", "--end", "2024-01-31"])


def build_all(work: Path, *extra: str):
    common = ["--symbol", "TESTUSDT", "--work-dir", str(work), *extra]
    metrics = run("build-parquet", "--dataset", "metrics", *common)
    trades = run("build-parquet", "--dataset", "trades", *common)
    return metrics, trades


def test_pipeline_builds_a_month_locally(tmp_path):
    make_raw(tmp_path)
    metrics, trades = build_all(tmp_path)
    assert metrics.exit_code == 0 and "built TESTUSDT metrics 2024-01" in metrics.output
    assert trades.exit_code == 0 and "built TESTUSDT trades 2024-01" in trades.output

    base = tmp_path / "processed" / "um"
    day1 = pl.read_parquet(base / "trades" / "symbol=TESTUSDT" / "date=2024-01-01" / "part.parquet")
    assert day1["agg_trade_id"].to_list() == [1, 2, 3]
    seconds = pl.read_parquet(
        base / "one_second" / "symbol=TESTUSDT" / "date=2024-01-02" / "part.parquet"
    )
    assert seconds.height == 86_400
    assert seconds["last_price"][0] == 102.0
    assert seconds["funding_rate"][0] == 0.0003
    assert seconds["open_interest"].null_count() == 86_400  # day 1's reading is too old

    stats = pl.read_parquet(
        tmp_path / "processed" / "_quality" / "um" / "TESTUSDT" / "2024-01.parquet"
    )
    assert stats["date"].to_list() == [DAY1, DAY2]
    assert stats["row_count"].to_list() == [3, 2]
    assert stats["gaps_over_60s"].to_list() == [1, 2]

    again = run("build-parquet", "--dataset", "trades", "--symbol", "TESTUSDT",
                "--work-dir", str(tmp_path))  # fmt: skip
    assert "skipped TESTUSDT trades 2024-01" in again.output

    manifest = runner.invoke(app, ["build-manifest", "--work-dir", str(tmp_path)])
    assert manifest.exit_code == 0, manifest.output
    table = pl.read_parquet(tmp_path / "processed" / "manifest.parquet")
    assert table.height == 5  # 2 trades days, 2 one-second days, 1 metrics month
    trades_row = table.filter(pl.col("path").str.contains("trades/symbol=TESTUSDT/date=2024-01-01"))
    assert trades_row["row_count"].to_list() == [3]
    assert all(len(sha) == 64 for sha in table["sha256"])

    report = run("quality-report", "--work-dir", str(tmp_path), "--out", str(tmp_path / "q.md"),
                 "--config-dir", str(make_config(tmp_path)))  # fmt: skip
    assert report.exit_code == 0, report.output
    assert "31 of 31 symbol-days excluded" in report.output


def make_config(tmp_path: Path) -> Path:
    """A config folder whose only asset is TESTUSDT."""
    source = Path(__file__).resolve().parents[1] / "configs"
    target = tmp_path / "configs"
    target.mkdir()
    for path in source.glob("*.yaml"):
        target.joinpath(path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    assets = target / "assets.yaml"
    text = assets.read_text(encoding="utf-8")
    start = text.index("symbols:")
    end = text.index("window:")
    block = "symbols:\n  - symbol: TESTUSDT\n    round_number_step: 1\n\n"
    assets.write_text(text[:start] + block + text[end:], encoding="utf-8")
    return target


class FakeS3:
    """In-memory stand-in for the boto3 S3 client."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[key] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[key])

    def head_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    def get_paginator(self, name: str) -> "FakeS3":
        return self

    def paginate(self, Bucket: str, Prefix: str) -> list[dict]:  # noqa: N803
        return [{"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)]}]


def test_pipeline_reads_from_and_writes_to_the_bucket(tmp_path, monkeypatch):
    seed = tmp_path / "seed"
    make_raw(seed)
    client = FakeS3()
    for path in seed.rglob("*"):
        if path.is_file():
            client.objects[storage.key_for(path, seed, "stop-loss-cascades/")] = path.read_bytes()
    monkeypatch.setenv("SLC_S3_BUCKET", "test-bucket")
    monkeypatch.setattr(storage, "make_client", lambda region: client)

    work = tmp_path / "work"
    metrics, trades = build_all(work, "--s3")
    assert metrics.exit_code == 0, metrics.output
    assert trades.exit_code == 0, trades.output
    keys = sorted(k.removeprefix("stop-loss-cascades/processed/") for k in client.objects
                  if "/processed/" in k)  # fmt: skip
    assert keys == [
        "_manifest/um/metrics/TESTUSDT/2024-01.parquet",
        "_manifest/um/trades/TESTUSDT/2024-01.parquet",
        "_quality/um/TESTUSDT/2024-01.parquet",
        "um/metrics/symbol=TESTUSDT/month=2024-01/part.parquet",
        "um/one_second/symbol=TESTUSDT/date=2024-01-01/part.parquet",
        "um/one_second/symbol=TESTUSDT/date=2024-01-02/part.parquet",
        "um/trades/symbol=TESTUSDT/date=2024-01-01/part.parquet",
        "um/trades/symbol=TESTUSDT/date=2024-01-02/part.parquet",
    ]
    leftovers = [p for p in work.rglob("*.parquet") if "_" not in p.parent.parent.parent.name]
    assert not [p for p in leftovers if "symbol=" in str(p)]  # data files were removed locally
    assert not list(work.rglob("*.zip"))

    fresh = tmp_path / "fresh"  # a new machine sees the finished month and skips it
    again = run("build-parquet", "--dataset", "trades", "--symbol", "TESTUSDT",
                "--work-dir", str(fresh), "--s3")  # fmt: skip
    assert "skipped TESTUSDT trades 2024-01" in again.output
    manifest = runner.invoke(app, ["build-manifest", "--work-dir", str(fresh), "--s3"])
    assert manifest.exit_code == 0, manifest.output
    assert "manifest: 5 files" in manifest.output
    assert "stop-loss-cascades/processed/manifest.parquet" in client.objects


def test_store_carry_comes_from_the_previous_month(tmp_path):
    store = pipeline.Store(root=tmp_path)
    part = pipeline.quality_part(store, Market.USD_M, "TESTUSDT", date(2023, 12, 1))
    row = quality.check_day(trades_frame([(7, 9.5, 1.0, T0 - 500, False)]), "TESTUSDT",
                            date(2023, 12, 31), T0 - DAY_MS)  # fmt: skip
    parquet.write_parquet(quality.day_stats_frame([row]), part)
    carry = pipeline.previous_carry(store, Market.USD_M, "TESTUSDT", DAY1)
    assert carry == quality.DayCarry(last_ts_ms=T0 - 500, last_agg_trade_id=7, last_price=9.5)
    assert pipeline.previous_carry(store, Market.USD_M, "TESTUSDT", date(2023, 12, 1)) is None


def test_build_levels_from_converted_klines(tmp_path):
    header = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
        "taker_buy_volume,taker_buy_quote_volume,ignore"
    )
    hour = 3_600_000
    rows = [
        f"{T0 + h * hour},100,{100 + h % 24},{90 + h % 24},100,1,"
        f"{T0 + (h + 1) * hour - 1},1,1,1,1,0"
        for h in range(72)
    ]
    kline_zip = (
        tmp_path / RAW_UM / "monthly" / "klines" / "TESTUSDT" / "1m" / "TESTUSDT-1m-2024-01.zip"
    )
    write_zip(kline_zip, header + "\n" + "\n".join(rows) + "\n")
    config = make_config(tmp_path)
    common = ["--symbol", "TESTUSDT", "--work-dir", str(tmp_path)]
    assert run("build-parquet", "--dataset", "klines", *common).exit_code == 0
    result = runner.invoke(app, ["build-levels", *common, "--config-dir", str(config)])
    assert result.exit_code == 0, result.output
    assert "prev_day 6" in result.output and "round_number 2000" in result.output

    levels = pl.read_parquet(
        tmp_path / "processed" / "um" / "levels" / "symbol=TESTUSDT" / "levels.parquet"
    )
    first = levels.filter(
        (pl.col("level_type") == "prev_day") & (pl.col("available_from") == T0 + DAY_MS)
    ).sort("side")
    assert first["price"].to_list() == [123.0, 90.0]  # high, low of 2024-01-01
    part = tmp_path / "processed" / "_manifest" / "um" / "levels" / "TESTUSDT" / "all.parquet"
    assert pl.read_parquet(part)["row_count"].to_list() == [levels.height]


def test_build_levels_needs_klines(tmp_path):
    config = make_config(tmp_path)
    args = ["build-levels", "--symbol", "TESTUSDT", "--work-dir", str(tmp_path)]
    result = runner.invoke(app, [*args, "--config-dir", str(config)])
    assert result.exit_code == 1 and "no converted klines" in result.output


# ------------------------------------------------- repairs and exceptions


def test_drop_repeated_trades_keeps_the_first_copy():
    rows = [
        (5, 10.0, 1.0, T0 + 10, False),
        (6, 10.0, 1.0, T0 + 20, False),
        (7, 11.0, 2.0, T0 + 30, True),
        (6, 10.0, 1.0, T0 + 20, False),  # exact repeat
        (7, 11.0, 2.0, T0 + 30, True),  # exact repeat
        (8, 12.0, 1.0, T0 + 40, False),
        (8, 12.5, 1.0, T0 + 40, False),  # same id, different price: not a repeat
    ]
    repaired, removed = quality.drop_repeated_trades(trades_frame(rows))
    assert removed == 2
    assert repaired["agg_trade_id"].to_list() == [5, 6, 7, 8, 8]
    assert quality.find_duplicate_trade_ids(repaired)["agg_trade_id"].to_list() == [8]

    carry = quality.DayCarry(last_ts_ms=T0 - 1, last_agg_trade_id=6, last_price=10.0)
    after_carry, removed = quality.drop_repeated_trades(trades_frame(rows), carry)
    assert removed == 4  # the two exact repeats plus ids 5 and 6 from the day before
    assert after_carry["agg_trade_id"].to_list() == [7, 8, 8]


def test_pipeline_repairs_repeated_trades_and_force_rebuilds(tmp_path):
    make_raw(tmp_path)
    doubled = TWO_DAYS[:3] + TWO_DAYS[:3] + TWO_DAYS[3:]
    trades = (
        tmp_path / RAW_UM / "monthly" / "aggTrades" / "TESTUSDT" / "TESTUSDT-aggTrades-2024-01.zip"
    )
    write_zip(trades, f"{HEADER}\n{trade_rows(doubled)}\n")
    _, built = build_all(tmp_path)
    assert built.exit_code == 0, built.output

    base = tmp_path / "processed" / "um"
    day1 = pl.read_parquet(base / "trades" / "symbol=TESTUSDT" / "date=2024-01-01" / "part.parquet")
    assert day1["agg_trade_id"].to_list() == [1, 2, 3]
    seconds = pl.read_parquet(
        base / "one_second" / "symbol=TESTUSDT" / "date=2024-01-01" / "part.parquet"
    )
    assert seconds["buy_volume"].sum() == 5.0  # not doubled
    stats_path = tmp_path / "processed" / "_quality" / "um" / "TESTUSDT" / "2024-01.parquet"
    stats = pl.read_parquet(stats_path)
    assert stats["duplicate_rows_removed"].to_list() == [3, 0]
    assert stats["duplicate_trade_ids"].to_list() == [0, 0]

    write_zip(trades, f"{HEADER}\n{trade_rows(TWO_DAYS)}\n")  # a corrected raw file
    common = ["--dataset", "trades", "--symbol", "TESTUSDT", "--work-dir", str(tmp_path)]
    assert "skipped" in run("build-parquet", *common).output
    assert "built TESTUSDT trades 2024-01" in run("build-parquet", *common, "--force").output
    assert pl.read_parquet(stats_path)["duplicate_rows_removed"].to_list() == [0, 0]


def clean_row(symbol: str, day: date, **counts: int) -> dict[str, object]:
    row = quality.check_day(
        trades_frame([(1, 5.0, 1.0, T0 + DAY_MS - 1_000, False)]), symbol, DAY1, T0
    )
    row.update({"date": day, "gaps_over_60s": 0, **counts})
    return row


def test_gap_rule_can_be_switched_off_and_days_kept_by_exception(tmp_path):
    stats = quality.day_stats_frame(
        [
            clean_row("AAA", DAY1, gaps_over_60s=3),
            clean_row("AAA", DAY2, price_outliers=7),
            clean_row("BBB", DAY1, price_outliers=7, duplicate_trade_ids=1),
            clean_row("BBB", DAY2, duplicate_rows_removed=40),
        ]
    )
    windows = {"AAA": (DAY1, DAY2), "BBB": (DAY1, DAY2)}
    keep = {
        ("AAA", DAY2): ("price_outliers", "real crash"),
        ("BBB", DAY1): ("price_outliers", "real crash"),
    }

    strict = quality.day_qualities(stats, windows)
    assert [r.excluded for r in strict] == [True, True, True, False]

    relaxed = quality.day_qualities(stats, windows, gap_rule=False, keep_days=keep)
    assert [r.excluded for r in relaxed] == [False, False, True, False]
    # an exception waives one named check only: BBB day 1 still fails on duplicates
    assert [r.kept_by_exception for r in relaxed] == [False, True, False, False]

    report = quality.write_quality_report(relaxed, tmp_path / "q.md", title="Q", gap_rule=False)
    text = report.read_text(encoding="utf-8")
    assert "does not exclude a day here" in text
    assert "| AAA | 2024-01-02 | price_outliers | 7 | real crash |" in text
    assert "| BBB | 2024-01-02 | 40 |  |" in text
    assert "| AAA | 2 | 0 | 0 | 1 | 0 | 1 | 0 | 1 |" in text
    assert pl.read_csv(tmp_path / "q_excluded_days.csv")["symbol"].to_list() == ["BBB"]


def test_older_day_stats_files_gain_the_new_column():
    old = quality.day_stats_frame([clean_row("AAA", DAY1)]).drop("duplicate_rows_removed")
    current = quality.with_current_columns(old)
    assert current.columns == list(quality.DAY_STATS_SCHEMA)
    assert current["duplicate_rows_removed"].to_list() == [0]
