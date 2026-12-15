from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from enterprise_rag.config.envconfig import get_env_setting
from enterprise_rag.infra.s3client import get_s3_client

if TYPE_CHECKING:
    from enterprise_rag.infra.sqs_consumer import S3ObjectEvent

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TEMP_ROOT = PROJECT_ROOT / ".tmp" / "s3_downloads"
TEMP_DIR_PREFIX = "enterprise_rag_s3_"


@dataclass
class DownloadedS3PDF:
    """Represents a PDF downloaded locally from S3 for ingestion."""

    bucket: str
    key: str
    file_name: str
    title: str
    local_path: Path
    size_bytes: int
    content_type: str = "application/pdf"
    download_dir: Path | None = None


def _build_local_path(download_dir: Path, s3_key: str) -> Path:
    """Map an S3 object key to a safe local path inside `download_dir`."""
    safe_parts = [
        part
        for part in PurePosixPath(s3_key.lstrip("/")).parts
        if part not in ("", ".", "..", "/")
    ]
    if not safe_parts:
        raise ValueError(f"Invalid S3 key: {s3_key!r}")
    return download_dir.joinpath(*safe_parts)


def load_docs(
    events: list[S3ObjectEvent],
    download_dir: str | Path | None = None,
    s3_client: Any = None,
) -> list[DownloadedS3PDF]:
    """Download all PDF files referenced by a batch of S3ObjectEvent items from S3."""
    if not events:
        return []

    if download_dir is not None:
        target_dir = Path(download_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
    else:
        DEFAULT_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        target_dir = Path(
            tempfile.mkdtemp(prefix=TEMP_DIR_PREFIX, dir=DEFAULT_TEMP_ROOT)
        )

    client = s3_client if s3_client is not None else get_s3_client()
    downloaded_docs: list[DownloadedS3PDF] = []

    for event in events:
        if not event.key.lower().endswith(".pdf"):
            logger.warning(
                "Skipping non-PDF S3 object: s3://%s/%s", event.bucket, event.key
            )
            continue

        local_path = _build_local_path(target_dir, event.key)
        local_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Downloading s3://%s/%s -> %s", event.bucket, event.key, local_path
        )
        client.download_file(event.bucket, event.key, str(local_path))

        downloaded_docs.append(
            DownloadedS3PDF(
                bucket=event.bucket,
                key=event.key,
                file_name=local_path.name,
                title=local_path.stem,
                local_path=local_path,
                size_bytes=local_path.stat().st_size,
                download_dir=target_dir,
            )
        )

    return downloaded_docs


def list_s3_pdf_keys(
    bucket_name: str | None = None,
    s3_prefix: str = "",
    s3_client: Any = None,
) -> tuple[str, list[str]]:
    """List all PDF object keys in an S3 bucket (optionally filtered by prefix)."""
    target_bucket = bucket_name or get_env_setting().S3_BUCKET
    if not target_bucket:
        raise ValueError(
            "S3 bucket is not configured. Set S3_BUCKET in .env or pass bucket_name."
        )

    client = s3_client if s3_client is not None else get_s3_client()
    normalized_prefix = s3_prefix.lstrip("/")
    pdf_keys: list[str] = []
    continuation_token: str | None = None

    while True:
        list_kwargs: dict[str, Any] = {"Bucket": target_bucket}
        if normalized_prefix:
            list_kwargs["Prefix"] = normalized_prefix
        if continuation_token:
            list_kwargs["ContinuationToken"] = continuation_token

        response = client.list_objects_v2(**list_kwargs)
        for obj in response.get("Contents", []):
            key = obj.get("Key", "")
            if key and key.lower().endswith(".pdf"):
                pdf_keys.append(key)

        if not response.get("IsTruncated"):
            break
        continuation_token = response.get("NextContinuationToken")
        if not continuation_token:
            break

    return target_bucket, pdf_keys


def load_docs_from_bucket(
    bucket_name: str | None = None,
    s3_prefix: str = "",
    s3_keys: list[str] | None = None,
    download_dir: str | Path | None = None,
    s3_client: Any = None,
) -> list[DownloadedS3PDF]:
    """List and download PDF files directly from an S3 bucket.

    If `s3_keys` is provided, downloads those keys instead of listing the bucket.
    """
    from enterprise_rag.infra.sqs_consumer import S3ObjectEvent

    target_bucket = bucket_name or get_env_setting().S3_BUCKET
    if not target_bucket:
        raise ValueError(
            "S3 bucket is not configured. Set S3_BUCKET in .env or pass bucket_name."
        )

    if s3_keys is not None:
        keys = [key.lstrip("/") for key in s3_keys if key and key.strip()]
    else:
        target_bucket, keys = list_s3_pdf_keys(
            bucket_name=target_bucket,
            s3_prefix=s3_prefix,
            s3_client=s3_client,
        )

    if not keys:
        return []

    events = [S3ObjectEvent(bucket=target_bucket, key=key) for key in keys]
    return load_docs(events, download_dir=download_dir, s3_client=s3_client)


def _ensure_within_project_dir(path: Path) -> Path:
    """Resolve `path` and ensure it is strictly inside `PROJECT_ROOT`."""
    project_root = PROJECT_ROOT.resolve()
    target = path.expanduser().resolve()
    if target == project_root or not target.is_relative_to(project_root):
        raise ValueError(
            f"Refusing to delete path outside project directory ({project_root}): {target}"
        )
    return target


def clear_temp_dir(temp_dir: str | Path | None = None) -> int:
    """Delete a specific temp directory or all `enterprise_rag_s3_*` folders inside the project directory.

    Refuses to delete `PROJECT_ROOT` itself or any path outside `PROJECT_ROOT`.

    Args:
        temp_dir: Path to a specific folder inside the project directory to remove.
            If None, removes all `TEMP_DIR_PREFIX` folders under `DEFAULT_TEMP_ROOT`.

    Returns:
        The number of directories removed.
    """
    if temp_dir is not None:
        target = _ensure_within_project_dir(Path(temp_dir))
        if not target.exists():
            return 0
        shutil.rmtree(target)
        logger.info("Removed temp download directory: %s", target)
        return 1

    base_temp = _ensure_within_project_dir(DEFAULT_TEMP_ROOT)
    if not base_temp.exists():
        return 0

    removed_count = 0
    for candidate in base_temp.glob(f"{TEMP_DIR_PREFIX}*"):
        if candidate.is_dir():
            safe_candidate = _ensure_within_project_dir(candidate)
            shutil.rmtree(safe_candidate)
            logger.info("Removed temp download directory: %s", safe_candidate)
            removed_count += 1

    return removed_count
