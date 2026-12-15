"""Checksum verification (PRD Stage 0).

Every raw zip is verified against the sha256 that Binance publishes in the sibling
``.CHECKSUM`` file before it is used. A mismatch means the file is discarded and
re-downloaded; raw files are never edited.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_CHUNK_BYTES = 1 << 20
_SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}")


def sha256_file(path: Path) -> str:
    """Compute the hex sha256 of a file, reading in chunks.

    Args:
        path: File to hash.

    Returns:
        Lower-case hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksum_file(text: str) -> str:
    """Extract the sha256 from the text of a Binance ``.CHECKSUM`` file.

    Args:
        text: Contents in ``<sha256>  <filename>`` form.

    Returns:
        Lower-case hex digest.

    Raises:
        ValueError: If the first field is not a 64-character hex digest.
    """
    fields = text.split()
    if not fields or not _SHA256_HEX.fullmatch(fields[0]):
        raise ValueError("not a .CHECKSUM file: expected '<sha256>  <filename>'")
    return fields[0].lower()


def verify_zip(zip_path: Path, checksum_path: Path) -> bool:
    """Verify a downloaded zip against its published ``.CHECKSUM`` file.

    Args:
        zip_path: The raw zip.
        checksum_path: The downloaded ``.CHECKSUM`` file for that zip.

    Returns:
        True if the computed sha256 equals the published one, else False.
    """
    published = parse_checksum_file(checksum_path.read_text(encoding="utf-8"))
    return sha256_file(zip_path) == published
