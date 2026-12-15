"""Rank USD-M perpetuals by volume on 1 Jan 2022, delisted ones included (PRD Stage 3).

Reads only public archive listings and one daily kline file per symbol. Prints the top
symbols with their first day and, if delisted, the first day without trading. The archive
keeps writing empty files after a contract settles, so delisting is read from the traded
volume and not from the file dates. The result is copied by hand into
configs/assets.yaml, so a run never changes the study by itself.
"""

from __future__ import annotations

import csv
import io
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision"
PREFIX = "data/futures/um/daily/klines/"
RANK_DAY = date(2022, 1, 1)
TOP = 20


def fetch(url: str) -> bytes:
    request = Request(
        quote(url, safe=":/?&=%"), headers={"User-Agent": "stop-loss-cascades-research"}
    )
    with urlopen(request, timeout=60) as response:
        return response.read()


def listing(prefix: str, tag: str, delimiter: str = "") -> list[str]:
    """Every key or common prefix under ``prefix``."""
    found: list[str] = []
    marker = ""
    while True:
        url = f"{LISTING}?prefix={prefix}&marker={marker}"
        text = fetch(url + (f"&delimiter={delimiter}" if delimiter else "")).decode()
        page = re.findall(rf"<{tag}>([^<]+)</{tag}>", text)
        page = [p for p in page if p != prefix]
        found += page
        if "<IsTruncated>true" not in text or not page:
            return found
        marker = page[-1]


def quote_volume(symbol: str, day: date = RANK_DAY) -> float | None:
    """Quote volume on ``day``, or None if the archive has no file for it."""
    url = f"{FILES}/{PREFIX}{symbol}/1d/{symbol}-1d-{day}.zip"
    try:
        data = fetch(url)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        rows = list(csv.reader(io.TextIOWrapper(archive.open(archive.namelist()[0]))))
    return float(rows[-1][7])


def life(symbol: str) -> tuple[date, date | None]:
    """First day in the archive and first day without trading (None if still trading)."""
    keys = listing(f"{PREFIX}{symbol}/1d/", "Key")
    found = {m[1] for k in keys if (m := re.search(r"(\d{4}-\d\d-\d\d)\.zip$", k))}
    days = [date.fromisoformat(d) for d in sorted(found)]
    if quote_volume(symbol, days[-1]):
        return days[0], None
    alive, dead = days.index(RANK_DAY), len(days) - 1
    while dead - alive > 1:
        middle = (alive + dead) // 2
        if quote_volume(symbol, days[middle]):
            alive = middle
        else:
            dead = middle
    return days[0], days[alive] + timedelta(days=1)


def main() -> None:
    folders = listing(PREFIX, "Prefix", "/")
    symbols = [f.removeprefix(PREFIX).strip("/") for f in folders]
    perpetuals = [s for s in symbols if s.isalnum()]  # dated futures carry an underscore
    with ThreadPoolExecutor(16) as pool:
        volumes = dict(zip(perpetuals, pool.map(quote_volume, perpetuals), strict=True))
        traded = {s: v for s, v in volumes.items() if v is not None}
        top = sorted(traded, key=lambda s: -traded[s])[:TOP]
        lives = list(pool.map(life, top))
    sys.stderr.write(f"{len(perpetuals)} perpetuals in the archive, {len(traded)} traded\n")
    for rank, (symbol, (first, gone)) in enumerate(zip(top, lives, strict=True), 1):
        print(f"{rank:2d} {symbol:14s} {traded[symbol] / 1e6:10.1f}M  {first}  {gone or 'listed'}")


if __name__ == "__main__":
    main()
