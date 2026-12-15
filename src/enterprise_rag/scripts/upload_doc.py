import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enterprise_rag.config.envconfig import get_env_setting
from enterprise_rag.infra.s3client import get_s3_client
from enterprise_rag.ingestion.scanner import PDFFile, scan_pdf_files


@dataclass
class UploadedPDF:
    """Represents a PDF file that has been uploaded to S3."""

    pdf: PDFFile
    s3_bucket: str
    s3_key: str
    uploaded: bool = True


def build_s3_key(relative_path: Path, s3_prefix: str = "") -> str:
    """Build a POSIX-style S3 object key from a relative path and optional prefix."""
    clean_prefix = s3_prefix.strip("/")
    posix_rel_path = relative_path.as_posix().lstrip("/")
    if clean_prefix:
        return f"{clean_prefix}/{posix_rel_path}"
    return posix_rel_path


def upload_pdf_to_s3(
    pdf: PDFFile,
    s3_prefix: str = "",
    bucket_name: str | None = None,
    s3_client: Any = None,
) -> UploadedPDF:
    """Upload a single PDFFile to S3 and return an UploadedPDF result."""
    target_bucket = bucket_name or get_env_setting().S3_BUCKET
    if not target_bucket:
        raise ValueError(
            "S3 bucket name is not configured. Set S3_BUCKET in .env or pass bucket_name."
        )

    s3_key = build_s3_key(pdf.relative_path, s3_prefix=s3_prefix)
    client = s3_client if s3_client is not None else get_s3_client()
    client.upload_file(
        str(pdf.file_path),
        target_bucket,
        s3_key,
        ExtraArgs={"ContentType": pdf.content_type},
    )

    return UploadedPDF(
        pdf=pdf,
        s3_bucket=target_bucket,
        s3_key=s3_key,
        uploaded=True,
    )


def upload_pdfs_from_source(
    source: str | Path,
    s3_prefix: str = "",
    bucket_name: str | None = None,
    s3_client: Any = None,
) -> list[UploadedPDF]:
    """Scan `source` (directory or single PDF file path) and upload discovered PDFs to S3."""
    pdfs = scan_pdf_files(source)
    if not pdfs:
        return []

    client = s3_client if s3_client is not None else get_s3_client()
    return [
        upload_pdf_to_s3(
            pdf,
            s3_prefix=s3_prefix,
            bucket_name=bucket_name,
            s3_client=client,
        )
        for pdf in pdfs
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan a directory or single PDF file and upload PDFs to S3."
    )
    parser.add_argument(
        "source",
        help="Path to a local directory containing PDFs or an absolute/relative path to a PDF file.",
    )
    parser.add_argument(
        "--prefix",
        default="documents",
        help="Optional S3 key prefix (default: 'documents').",
    )
    parser.add_argument(
        "--bucket",
        default=None,
        help="Optional S3 bucket name override (defaults to S3_BUCKET from .env).",
    )
    args = parser.parse_args()

    uploaded_pdfs = upload_pdfs_from_source(
        source=args.source,
        s3_prefix=args.prefix,
        bucket_name=args.bucket,
    )
    print(f"Uploaded {len(uploaded_pdfs)} PDF file(s):")
    for item in uploaded_pdfs:
        print(
            f" - {item.pdf.file_path} -> s3://{item.s3_bucket}/{item.s3_key} "
            f"({item.pdf.size_bytes} bytes)"
        )


if __name__ == "__main__":
    main()
