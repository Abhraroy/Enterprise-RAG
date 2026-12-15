import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from enterprise_rag.ingestion.load_S3_docs import (
    DownloadedS3PDF,
    clear_temp_dir,
    load_docs_from_bucket,
)

logger = logging.getLogger(__name__)


@dataclass
class IngestedPDFSummary:
    """Summary of a single PDF processed by the ingestion pipeline."""

    s3_bucket: str
    s3_key: str
    file_name: str
    title: str
    size_bytes: int
    page_count: int
    chunk_count: int


def load_document(pdf: DownloadedS3PDF | str | Path) -> list[Document]:
    """Load a single PDF file into a list of LangChain `Document` objects (one per page).

    Accepts either a `DownloadedS3PDF` produced by `load_S3_docs.load_docs` or a
    local PDF file path. When given a `DownloadedS3PDF`, enriches each page's
    metadata with S3 bucket/key and file metadata.
    """
    is_s3_pdf = isinstance(pdf, DownloadedS3PDF)
    file_path = pdf.local_path if is_s3_pdf else Path(pdf).expanduser().resolve()

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {file_path}")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"File is not a PDF: {file_path}")

    loader = PyPDFLoader(str(file_path))
    documents = loader.load()

    for doc in documents:
        if is_s3_pdf:
            doc.metadata.update(
                {
                    "source": f"s3://{pdf.bucket}/{pdf.key}",
                    "s3_bucket": pdf.bucket,
                    "s3_key": pdf.key,
                    "file_name": pdf.file_name,
                    "title": pdf.title,
                    "size_bytes": pdf.size_bytes,
                    "content_type": pdf.content_type,
                }
            )
        else:
            doc.metadata.setdefault("file_name", file_path.name)
            doc.metadata.setdefault("title", file_path.stem)
            doc.metadata.setdefault("content_type", "application/pdf")

    return documents


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Chunk a list of LangChain `Document` objects into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return text_splitter.split_documents(documents)


def ingest_s3_bucket(
    bucket_name: str | None = None,
    s3_prefix: str = "",
    s3_keys: list[str] | None = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    s3_client: Any = None,
) -> list[IngestedPDFSummary]:
    """Download PDFs from S3 and run them through loading and chunking."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    downloaded_docs = load_docs_from_bucket(
        bucket_name=bucket_name,
        s3_prefix=s3_prefix,
        s3_keys=s3_keys,
        s3_client=s3_client,
    )
    if not downloaded_docs:
        return []

    summaries: list[IngestedPDFSummary] = []
    try:
        for pdf in downloaded_docs:
            pages = load_document(pdf)
            chunks = chunk_documents(
                pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            logger.info(
                "Ingested s3://%s/%s: %d page(s) -> %d chunk(s).",
                pdf.bucket,
                pdf.key,
                len(pages),
                len(chunks),
            )
            # =================================================================
            # TODO: Pass `chunks` to embedding + vector indexing once implemented.
            # =================================================================
            summaries.append(
                IngestedPDFSummary(
                    s3_bucket=pdf.bucket,
                    s3_key=pdf.key,
                    file_name=pdf.file_name,
                    title=pdf.title,
                    size_bytes=pdf.size_bytes,
                    page_count=len(pages),
                    chunk_count=len(chunks),
                )
            )
    finally:
        temp_dirs = {
            doc.download_dir for doc in downloaded_docs if doc.download_dir is not None
        }
        for temp_dir in temp_dirs:
            clear_temp_dir(temp_dir)

    return summaries
