"""Offline tests for the Stage 0 downloader, checksum check and aggTrades read-back.

Nothing here touches the network: ``urlopen`` is replaced with a fake that serves
bytes from a dictionary.
"""

import hashlib
import io
import json
import zipfile
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import polars as pl
import pytest
from typer.testing import CliRunner

from stop_loss_cascades.cli import app
from stop_loss_cascades.data import checksum, download, storage
from stop_loss_cascades.data.download import Dataset, Frequency, Market, archive_url
from stop_loss_cascades.data.parquet import AGG_TRADES_SCHEMA, read_agg_trades_zip

DAY = date(2024, 1, 1)
ROOT = "https://data.binance.vision/data/futures/um"
runner = CliRunner()


def make_zip(csv_text: str, member: str = "BTCUSDT-aggTrades-2024-01-01.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, csv_text)
    return buffer.getvalue()


@pytest.fixture
def tape_csv(fixtures_dir: Path) -> str:
    return (fixtures_dir / "synthetic_trades.csv").read_text(encoding="utf-8")


@pytest.fixture
def served(monkeypatch) -> dict[str, bytes]:
    """URL -> bytes served by a fake ``urlopen``; unknown URLs give a 404."""
    pages: dict[str, bytes] = {}

    def fake_urlopen(request, timeout=None):
        url = request.full_url
        if url not in pages:
            raise HTTPError(url, 404, "Not Found", None, None)
        return io.BytesIO(pages[url])

    monkeypatch.setattr(download, "urlopen", fake_urlopen)
    return pages


# --------------------------------------------------------------------------- URLs


@pytest.mark.parametrize(
    ("dataset", "tail"),
    [
        (Dataset.AGG_TRADES, "daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-01-01.zip"),
        (Dataset.KLINES_1M, "daily/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01-01.zip"),
        (Dataset.METRICS, "daily/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-01.zip"),
        (
            Dataset.LIQUIDATION_SNAPSHOT,
            "daily/liquidationSnapshot/BTCUSDT/BTCUSDT-liquidationSnapshot-2024-01-01.zip",
        ),
    ],
)
def test_daily_archive_urls(dataset, tail):
    assert archive_url(dataset, "BTCUSDT", DAY) == f"{ROOT}/{tail}"


def test_monthly_and_checksum_urls():
    monthly = archive_url(Dataset.AGG_TRADES, "ETHUSDT", date(2024, 3, 17), Frequency.MONTHLY)
    assert monthly == f"{ROOT}/monthly/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2024-03.zip"
    klines = archive_url(Dataset.KLINES_1M, "ETHUSDT", DAY, Frequency.MONTHLY, checksum=True)
    assert klines == f"{ROOT}/monthly/klines/ETHUSDT/1m/ETHUSDT-1m-2024-01.zip.CHECKSUM"


def test_coin_margined_urls():
    base = "https://data.binance.vision/data/futures/cm"
    snap = archive_url(Dataset.LIQUIDATION_SNAPSHOT, "BTCUSD_PERP", DAY, market=Market.COIN_M)
    name = "BTCUSD_PERP-liquidationSnapshot-2024-01-01.zip"
    assert snap == f"{base}/daily/liquidationSnapshot/BTCUSD_PERP/{name}"
    trades = archive_url(
        Dataset.AGG_TRADES, "ETHUSD_PERP", DAY, Frequency.MONTHLY, market=Market.COIN_M
    )
    assert trades == f"{base}/monthly/aggTrades/ETHUSD_PERP/ETHUSD_PERP-aggTrades-2024-01.zip"


@pytest.mark.parametrize("dataset", [Dataset.METRICS, Dataset.LIQUIDATION_SNAPSHOT])
def test_daily_only_datasets_reject_monthly(dataset):
    with pytest.raises(ValueError, match="daily files only"):
        archive_url(dataset, "BTCUSDT", DAY, Frequency.MONTHLY)


@pytest.mark.parametrize("symbol", ["btcusdt", "BTC/USDT", "../BTCUSDT", "", "_PERP", "A__B"])
def test_bad_symbols_rejected(symbol):
    with pytest.raises(ValueError, match="symbol"):
        archive_url(Dataset.AGG_TRADES, symbol, DAY)


# ----------------------------------------------------------------------- download


def test_download_mirrors_archive_layout_and_keeps_bytes(served, tmp_path):
    url = archive_url(Dataset.AGG_TRADES, "BTCUSDT", DAY)
    served[url] = b"raw zip bytes"
    path = download.download_file(url, tmp_path)
    expected = tmp_path.joinpath(
        "futures", "um", "daily", "aggTrades", "BTCUSDT", "BTCUSDT-aggTrades-2024-01-01.zip"
    )
    assert path == expected
    assert path.read_bytes() == b"raw zip bytes"
    assert not list(tmp_path.rglob("*.part"))


def test_download_skips_existing_unless_overwrite(served, tmp_path):
    url = archive_url(Dataset.AGG_TRADES, "BTCUSDT", DAY)
    served[url] = b"first"
    path = download.download_file(url, tmp_path)
    served[url] = b"second"
    assert download.download_file(url, tmp_path).read_bytes() == b"first"
    assert download.download_file(url, tmp_path, overwrite=True).read_bytes() == b"second"
    assert path.exists()


def test_failed_download_leaves_nothing_behind(served, tmp_path):
    url = archive_url(Dataset.AGG_TRADES, "BTCUSDT", DAY)
    with pytest.raises(HTTPError):
        download.download_file(url, tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/data/futures/um/daily/aggTrades/BTCUSDT/x.zip",
        "https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/x.zip",
        "https://data.binance.vision/data/futures/um/../../x.zip",
        "https://data.binance.vision/data/futures/xx/daily/aggTrades/BTCUSDT/x.zip",
    ],
)
def test_download_refuses_urls_outside_the_archive(url, tmp_path):
    with pytest.raises(ValueError, match="futures URL"):
        download.download_file(url, tmp_path)


# ----------------------------------------------------------------------- checksum


def test_sha256_and_checksum_parsing(tmp_path):
    path = tmp_path / "a.zip"
    path.write_bytes(b"abc" * 500_000)
    digest = hashlib.sha256(b"abc" * 500_000).hexdigest()
    assert checksum.sha256_file(path) == digest
    assert checksum.parse_checksum_file(f"{digest.upper()}  a.zip\n") == digest


@pytest.mark.parametrize("text", ["", "not-a-digest  a.zip", "abc123  a.zip"])
def test_malformed_checksum_file_rejected(text):
    with pytest.raises(ValueError, match="CHECKSUM"):
        checksum.parse_checksum_file(text)


def test_verify_zip_detects_a_changed_file(tmp_path):
    zip_path = tmp_path / "a.zip"
    sum_path = tmp_path / "a.zip.CHECKSUM"
    zip_path.write_bytes(b"payload")
    sum_path.write_text(f"{hashlib.sha256(b'payload').hexdigest()}  a.zip\n", encoding="utf-8")
    assert checksum.verify_zip(zip_path, sum_path) is True
    zip_path.write_bytes(b"payloae")
    assert checksum.verify_zip(zip_path, sum_path) is False


# ---------------------------------------------------------------------- read-back


def test_read_back_with_header(tape_csv, synthetic_tape, tmp_path):
    path = tmp_path / "t.zip"
    path.write_bytes(make_zip(tape_csv))
    trades = read_agg_trades_zip(path)
    assert trades.schema == AGG_TRADES_SCHEMA
    assert trades.height == synthetic_tape.height
    assert trades["ts_ms"].to_list() == synthetic_tape["transact_time"].to_list()
    assert trades["qty"].to_list() == synthetic_tape["quantity"].to_list()
    assert trades["is_buyer_maker"].to_list() == synthetic_tape["is_buyer_maker"].to_list()


def test_read_back_without_header_matches(tape_csv, tmp_path):
    with_header = tmp_path / "h.zip"
    without_header = tmp_path / "n.zip"
    with_header.write_bytes(make_zip(tape_csv))
    without_header.write_bytes(make_zip(tape_csv.split("\n", 1)[1]))
    assert read_agg_trades_zip(without_header).equals(read_agg_trades_zip(with_header))


def test_read_back_rejects_unexpected_zip_contents(tape_csv, tmp_path):
    path = tmp_path / "two.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.csv", tape_csv)
        archive.writestr("b.csv", tape_csv)
    with pytest.raises(ValueError, match="exactly one CSV"):
        read_agg_trades_zip(path)


# ------------------------------------------------------------------------ funding


def test_funding_history_pages_until_the_range_is_covered(monkeypatch):
    monkeypatch.setattr(download, "FUNDING_PAGE_LIMIT", 2)
    history = [(t, 0.0001 * (i + 1)) for i, t in enumerate(range(1000, 6000, 1000))]
    queries: list[dict[str, list[str]]] = []

    def fake_urlopen(request, timeout=None):
        parts = urlsplit(request.full_url)
        assert f"{parts.scheme}://{parts.netloc}{parts.path}" == download.FUNDING_URL
        query = parse_qs(parts.query)
        queries.append(query)
        lo, hi = int(query["startTime"][0]), int(query["endTime"][0])
        rows = [
            {"symbol": "BTCUSDT", "fundingTime": t, "fundingRate": f"{r:.8f}", "markPrice": "1"}
            for t, r in history
            if lo <= t <= hi
        ]
        return io.BytesIO(json.dumps(rows[:2]).encode())

    monkeypatch.setattr(download, "urlopen", fake_urlopen)
    frame = download.fetch_funding_history("BTCUSDT", 1000, 5000)
    assert frame.schema == {
        "symbol": pl.String,
        "funding_time_ms": pl.Int64,
        "funding_rate": pl.Float64,
    }
    assert frame["funding_time_ms"].to_list() == [1000, 2000, 3000, 4000]  # end is exclusive
    assert frame["funding_rate"].to_list() == pytest.approx([0.0001, 0.0002, 0.0003, 0.0004])
    assert [q["startTime"][0] for q in queries] == ["1000", "2001", "4001"]
    assert all("signature" not in q and "apiKey" not in q for q in queries)


# ---------------------------------------------------------------------------- CLI


def serve_day(served: dict[str, bytes], payload: bytes, published_sha: str | None = None) -> None:
    sha = published_sha or hashlib.sha256(payload).hexdigest()
    served[archive_url(Dataset.AGG_TRADES, "BTCUSDT", DAY)] = payload
    served[archive_url(Dataset.AGG_TRADES, "BTCUSDT", DAY, checksum=True)] = (
        f"{sha}  BTCUSDT-aggTrades-2024-01-01.zip\n".encode()
    )


def run_download(tmp_path: Path, *extra: str):
    args = ["download", "--symbol", "BTCUSDT", "--start", "2024-01-01", "--raw-dir", str(tmp_path)]
    return runner.invoke(app, [*args, *extra])


def test_cli_downloads_verifies_and_reads_back_one_day(served, tape_csv, tmp_path):
    serve_day(served, make_zip(tape_csv))
    result = run_download(tmp_path, "--read-back")
    assert result.exit_code == 0, result.output
    assert "verified" in result.output
    assert "read back 57 rows" in result.output
    assert len(list(tmp_path.rglob("*.zip"))) == 1
    assert len(list(tmp_path.rglob("*.CHECKSUM"))) == 1


def test_cli_discards_a_file_that_fails_its_checksum(served, tape_csv, tmp_path):
    serve_day(served, make_zip(tape_csv), published_sha="0" * 64)
    result = run_download(tmp_path)
    assert result.exit_code == 1
    assert "checksum mismatch" in result.output
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_cli_downloads_again_after_one_bad_copy(served, tape_csv, tmp_path, monkeypatch):
    good = make_zip(tape_csv)
    serve_day(served, good)
    zip_url = archive_url(Dataset.AGG_TRADES, "BTCUSDT", DAY)
    real = download.urlopen
    calls = {"n": 0}

    def flaky(request, timeout=None):
        if request.full_url == zip_url:
            calls["n"] += 1
            if calls["n"] == 1:
                return io.BytesIO(b"truncated")
        return real(request, timeout)

    monkeypatch.setattr(download, "urlopen", flaky)
    result = run_download(tmp_path)
    assert result.exit_code == 0, result.output
    assert next(tmp_path.rglob("*.zip")).read_bytes() == good


def test_cli_reports_a_missing_archive_file(served, tmp_path):
    result = run_download(tmp_path)
    assert result.exit_code == 1
    assert "404" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["download"],
        ["download", "--start", "2024-01-02", "--end", "2024-01-01"],
        ["download", "--start", "2024-01-01", "--dataset", "orders"],
        ["download", "--start", "2024-01-01", "--dataset", "klines", "--read-back"],
    ],
)
def test_cli_rejects_bad_arguments(args):
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "Error:" in result.output


def test_cli_lists_missing_files_and_keeps_going(served, tape_csv, tmp_path):
    serve_day(served, make_zip(tape_csv))
    result = run_download(tmp_path, "--end", "2024-01-02")
    assert result.exit_code == 1
    assert "missing (404)" in result.output and "2024-01-02" in result.output
    assert "done: 1 verified, 0 already in S3, 1 missing" in result.output


def test_cli_monthly_frequency(served, tape_csv, tmp_path):
    payload = make_zip(tape_csv)
    sha = hashlib.sha256(payload).hexdigest()
    for month in (date(2024, 1, 1), date(2024, 2, 1)):
        args = (Dataset.AGG_TRADES, "BTCUSDT", month, Frequency.MONTHLY)
        served[archive_url(*args)] = payload
        served[archive_url(*args, checksum=True)] = f"{sha}  x.zip\n".encode()
    result = run_download(tmp_path, "--end", "2024-02-10", "--frequency", "monthly")
    assert result.exit_code == 0, result.output
    names = sorted(p.name for p in tmp_path.rglob("*.zip"))
    assert names == ["BTCUSDT-aggTrades-2024-01.zip", "BTCUSDT-aggTrades-2024-02.zip"]


def test_cli_rejects_monthly_for_daily_only_dataset():
    args = ["download", "--start", "2024-01-01", "--dataset", "metrics", "--frequency", "monthly"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "no monthly files" in result.output


# ------------------------------------------------------------------- retries, S3


def test_month_starts():
    assert download.month_starts(date(2023, 11, 20), date(2024, 2, 1)) == [
        date(2023, 11, 1),
        date(2023, 12, 1),
        date(2024, 1, 1),
        date(2024, 2, 1),
    ]


def test_download_retries_transient_errors(tmp_path, monkeypatch):
    url = archive_url(Dataset.AGG_TRADES, "BTCUSDT", DAY)
    outcomes = [HTTPError(url, 503, "busy", None, None), TimeoutError("slow"), b"ok"]

    def fake_urlopen(request, timeout=None):
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return io.BytesIO(outcome)

    monkeypatch.setattr(download, "urlopen", fake_urlopen)
    assert download.download_file(url, tmp_path).read_bytes() == b"ok"
    assert outcomes == []


class FakeS3:
    """Stands in for the boto3 client: an in-memory key -> bytes store."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        assert bucket == "test-bucket"
        self.objects[key] = Path(filename).read_bytes()


@pytest.fixture
def fake_s3(monkeypatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setenv("SLC_S3_BUCKET", "test-bucket")
    monkeypatch.setattr(storage, "make_client", lambda region: client)
    monkeypatch.setattr(storage, "object_exists", lambda c, bucket, key: key in c.objects)
    return client


def test_raw_key_mirrors_local_layout(tmp_path):
    path = tmp_path / "futures" / "um" / "daily" / "aggTrades" / "BTCUSDT" / "a.zip"
    key = storage.raw_key(path, tmp_path, "stop-loss-cascades/")
    assert key == "stop-loss-cascades/raw/futures/um/daily/aggTrades/BTCUSDT/a.zip"


def test_cli_uploads_then_skips_what_is_already_in_s3(served, fake_s3, tape_csv, tmp_path):
    payload = make_zip(tape_csv)
    serve_day(served, payload)
    first = run_download(tmp_path, "--to-s3")
    assert first.exit_code == 0, first.output
    key = (
        "stop-loss-cascades/raw/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-01-01.zip"
    )
    assert fake_s3.objects[key] == payload
    assert f"{key}.CHECKSUM" in fake_s3.objects
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]  # local copies removed

    served.clear()  # a second run must not touch the archive at all
    second = run_download(tmp_path, "--to-s3")
    assert second.exit_code == 0, second.output
    assert "done: 0 verified, 1 already in S3, 0 missing" in second.output


def test_cli_to_s3_needs_the_bucket_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("SLC_S3_BUCKET", raising=False)
    result = run_download(tmp_path, "--to-s3")
    assert result.exit_code == 1
    assert "SLC_S3_BUCKET" in result.output


def test_cli_coin_margined_defaults_to_the_validation_contracts(served, tape_csv, tmp_path):
    payload = make_zip(tape_csv)
    sha = hashlib.sha256(payload).hexdigest()
    contracts = ["BTCUSD_PERP", "ETHUSD_PERP", "SOLUSD_PERP", "AVAXUSD_PERP"]
    for contract in contracts:
        args = (Dataset.LIQUIDATION_SNAPSHOT, contract, DAY)
        served[archive_url(*args, market=Market.COIN_M)] = payload
        served[archive_url(*args, market=Market.COIN_M, checksum=True)] = f"{sha}  x\n".encode()
    args = ["download", "--market", "cm", "--dataset", "liquidationSnapshot"]
    result = runner.invoke(app, [*args, "--start", "2024-01-01", "--raw-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    folders = sorted(p.parent.name for p in tmp_path.rglob("*.zip"))
    assert folders == sorted(contracts)
    assert all("cm" in p.parts for p in tmp_path.rglob("*.zip"))


def test_cli_has_no_usd_m_snapshots_and_no_coin_margined_funding():
    snap = runner.invoke(
        app, ["download", "--dataset", "liquidationSnapshot", "--start", "2024-01-01"]
    )
    assert snap.exit_code == 1 and "--market cm" in snap.output
    funding = ["download", "--dataset", "fundingRate", "--market", "cm", "--start", "2024-01-01"]
    assert runner.invoke(app, funding).exit_code == 1
