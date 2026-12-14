"""Checksum verification (PRD Stage 0).

Every raw zip is verified against the sha256 that Binance publishes in the sibling
``.CHECKSUM`` file before it is used. A mismatch means the file is discarded and
re-downloaded; raw files are never edited.
"""

from __future__ import annotations

from pathlib import Path


def sha256_file(path: Path) -> str:
    """Compute the hex sha256 of a file, reading in chunks.

    Args:
        path: File to hash.

    Returns:
        Lower-case hex digest.
    """
    raise NotImplementedError("TODO(Stage 0): chunked sha256 of a file")


def parse_checksum_file(text: str) -> str:
    """Extract the sha256 from the text of a Binance ``.CHECKSUM`` file.

    Args:
        text: Contents in ``<sha256>  <filename>`` form.

    Returns:
        Lower-case hex digest.
    """
    raise NotImplementedError("TODO(Stage 0): parse '.CHECKSUM' file contents")


def verify_zip(zip_path: Path, checksum_path: Path) -> bool:
    """Verify a downloaded zip against its published ``.CHECKSUM`` file.

    Args:
        zip_path: The raw zip.
        checksum_path: The downloaded ``.CHECKSUM`` file for that zip.

    Returns:
        True if the computed sha256 equals the published one, else False.
    """
    raise NotImplementedError("TODO(Stage 0): compare computed vs published sha256")
