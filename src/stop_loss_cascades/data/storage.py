"""Raw-file storage in the private S3 bucket (PRD Stage 1).

Verified raw files are uploaded under ``<prefix>raw/`` with the same folder layout as
the public archive. The bucket name comes from the environment (``SLC_S3_BUCKET``),
never from the repository, and credentials come from the instance role or the local
AWS profile.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

RAW_FOLDER = "raw"
"""Folder under the project prefix that holds raw files exactly as downloaded."""


def bucket_from_env(variable: str) -> str:
    """Read the bucket name from an environment variable.

    Args:
        variable: Name of the variable, e.g. ``"SLC_S3_BUCKET"``.

    Returns:
        The bucket name.

    Raises:
        ValueError: If the variable is unset or empty.
    """
    bucket = os.environ.get(variable, "").strip()
    if not bucket:
        raise ValueError(f"environment variable {variable} is not set")
    return bucket


def raw_key(local_path: Path, raw_dir: Path, prefix: str) -> str:
    """S3 key for a raw file, mirroring its path under local raw storage.

    Args:
        local_path: File under ``raw_dir``.
        raw_dir: Root of local raw storage.
        prefix: Project prefix in the bucket, e.g. ``"stop-loss-cascades/"``.

    Returns:
        ``<prefix>raw/<path relative to raw_dir>`` with forward slashes.
    """
    relative = local_path.relative_to(raw_dir).as_posix()
    return f"{prefix.strip('/')}/{RAW_FOLDER}/{relative}"


def make_client(region: str) -> Any:
    """Create an S3 client for the project region."""
    import boto3

    return boto3.client("s3", region_name=region)


def object_exists(client: Any, bucket: str, key: str) -> bool:
    """Return True if the object exists, False on a 404; other errors propagate."""
    from botocore.exceptions import ClientError

    try:
        client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise
    return True


def upload_file(client: Any, local_path: Path, bucket: str, key: str) -> None:
    """Upload one file unchanged (multipart for large files)."""
    client.upload_file(str(local_path), bucket, key)


def key_for(local_path: Path, root: Path, prefix: str) -> str:
    """S3 key for any project file: ``<prefix>/<path relative to root>``."""
    return f"{prefix.strip('/')}/{local_path.relative_to(root).as_posix()}"


def download_file(client: Any, bucket: str, key: str, local_path: Path) -> Path:
    """Download one object to ``local_path``, creating parent folders."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(bucket, key, str(local_path))
    return local_path


def list_keys(client: Any, bucket: str, key_prefix: str) -> list[str]:
    """All object keys under ``key_prefix``, sorted."""
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=key_prefix):
        keys.extend(item["Key"] for item in page.get("Contents", []))
    return sorted(keys)
