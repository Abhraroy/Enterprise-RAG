import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from pypdf import PdfWriter

from enterprise_rag.ingestion.ingestion import (
    IngestedPDFSummary,
    chunk_documents,
    ingest_s3_bucket,
    load_document,
)
from enterprise_rag.ingestion.load_S3_docs import DownloadedS3PDF


def _create_blank_pdf(path: Path, num_pages: int = 2) -> Path:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    with path.open("wb") as f:
        writer.write(f)
    return path


class TestIngestionLoadDocument(unittest.TestCase):
    def test_load_document_from_downloaded_s3_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = _create_blank_pdf(Path(tmpdir) / "handbook.pdf", num_pages=2)
            s3_pdf = DownloadedS3PDF(
                bucket="rag-bucket",
                key="documents/handbook.pdf",
                file_name="handbook.pdf",
                title="handbook",
                local_path=pdf_path,
                size_bytes=pdf_path.stat().st_size,
            )

            docs = load_document(s3_pdf)

            self.assertEqual(len(docs), 2)
            self.assertTrue(all(isinstance(d, Document) for d in docs))
            self.assertEqual(docs[0].metadata["source"], "s3://rag-bucket/documents/handbook.pdf")
            self.assertEqual(docs[0].metadata["s3_bucket"], "rag-bucket")
            self.assertEqual(docs[0].metadata["s3_key"], "documents/handbook.pdf")
            self.assertEqual(docs[0].metadata["file_name"], "handbook.pdf")
            self.assertEqual(docs[0].metadata["title"], "handbook")
            self.assertEqual(docs[0].metadata["page"], 0)
            self.assertEqual(docs[1].metadata["page"], 1)

    def test_load_document_from_local_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = _create_blank_pdf(Path(tmpdir) / "policy.pdf", num_pages=1)

            docs = load_document(pdf_path)

            self.assertEqual(len(docs), 1)
            self.assertIsInstance(docs[0], Document)
            self.assertEqual(docs[0].metadata["file_name"], "policy.pdf")
            self.assertEqual(docs[0].metadata["title"], "policy")

    def test_load_document_raises_for_missing_or_non_pdf(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_document("C:/nonexistent/file.pdf")

        with tempfile.TemporaryDirectory() as tmpdir:
            txt_path = Path(tmpdir) / "notes.txt"
            txt_path.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_document(txt_path)

    def test_chunk_documents_splits_text_and_preserves_metadata(self) -> None:
        docs = [
            Document(
                page_content="A" * 2500,
                metadata={
                    "source": "s3://rag-bucket/documents/handbook.pdf",
                    "file_name": "handbook.pdf",
                    "page": 0,
                },
            )
        ]

        chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c.page_content) <= 1000 for c in chunks))
        self.assertTrue(
            all(
                c.metadata["source"] == "s3://rag-bucket/documents/handbook.pdf"
                and c.metadata["file_name"] == "handbook.pdf"
                and c.metadata["page"] == 0
                for c in chunks
            )
        )

    @patch("enterprise_rag.ingestion.ingestion.clear_temp_dir")
    @patch("enterprise_rag.ingestion.ingestion.chunk_documents")
    @patch("enterprise_rag.ingestion.ingestion.load_document")
    @patch("enterprise_rag.ingestion.ingestion.load_docs_from_bucket")
    def test_ingest_s3_bucket_loads_chunks_and_cleans_up(
        self,
        mock_load_docs_from_bucket: MagicMock,
        mock_load_document: MagicMock,
        mock_chunk_documents: MagicMock,
        mock_clear_temp_dir: MagicMock,
    ) -> None:
        temp_dir = Path("C:/fake/.tmp/s3_downloads/enterprise_rag_s3_abc")
        pdf = DownloadedS3PDF(
            bucket="rag-bucket",
            key="documents/handbook.pdf",
            file_name="handbook.pdf",
            title="handbook",
            local_path=temp_dir / "documents" / "handbook.pdf",
            size_bytes=4096,
            download_dir=temp_dir,
        )
        pages = [
            Document(page_content="page 1", metadata={"page": 0}),
            Document(page_content="page 2", metadata={"page": 1}),
        ]
        chunks = [
            Document(page_content="chunk 1", metadata={"page": 0}),
            Document(page_content="chunk 2", metadata={"page": 0}),
            Document(page_content="chunk 3", metadata={"page": 1}),
        ]

        mock_load_docs_from_bucket.return_value = [pdf]
        mock_load_document.return_value = pages
        mock_chunk_documents.return_value = chunks

        summaries = ingest_s3_bucket(
            bucket_name="rag-bucket",
            s3_prefix="documents",
            chunk_size=500,
            chunk_overlap=50,
        )

        self.assertEqual(
            summaries,
            [
                IngestedPDFSummary(
                    s3_bucket="rag-bucket",
                    s3_key="documents/handbook.pdf",
                    file_name="handbook.pdf",
                    title="handbook",
                    size_bytes=4096,
                    page_count=2,
                    chunk_count=3,
                )
            ],
        )
        mock_load_docs_from_bucket.assert_called_once_with(
            bucket_name="rag-bucket",
            s3_prefix="documents",
            s3_keys=None,
            s3_client=None,
        )
        mock_load_document.assert_called_once_with(pdf)
        mock_chunk_documents.assert_called_once_with(
            pages, chunk_size=500, chunk_overlap=50
        )
        mock_clear_temp_dir.assert_called_once_with(temp_dir)

    @patch("enterprise_rag.ingestion.ingestion.clear_temp_dir")
    @patch("enterprise_rag.ingestion.ingestion.load_document")
    @patch("enterprise_rag.ingestion.ingestion.load_docs_from_bucket")
    def test_ingest_s3_bucket_cleans_up_on_error(
        self,
        mock_load_docs_from_bucket: MagicMock,
        mock_load_document: MagicMock,
        mock_clear_temp_dir: MagicMock,
    ) -> None:
        temp_dir = Path("C:/fake/.tmp/s3_downloads/enterprise_rag_s3_err")
        pdf = DownloadedS3PDF(
            bucket="rag-bucket",
            key="documents/bad.pdf",
            file_name="bad.pdf",
            title="bad",
            local_path=temp_dir / "documents" / "bad.pdf",
            size_bytes=128,
            download_dir=temp_dir,
        )
        mock_load_docs_from_bucket.return_value = [pdf]
        mock_load_document.side_effect = RuntimeError("corrupt pdf")

        with self.assertRaisesRegex(RuntimeError, "corrupt pdf"):
            ingest_s3_bucket(bucket_name="rag-bucket")

        mock_clear_temp_dir.assert_called_once_with(temp_dir)

    def test_ingest_s3_bucket_validates_chunk_params(self) -> None:
        with self.assertRaises(ValueError):
            ingest_s3_bucket(chunk_size=100, chunk_overlap=100)
        with self.assertRaises(ValueError):
            ingest_s3_bucket(chunk_size=0, chunk_overlap=0)


if __name__ == "__main__":
    unittest.main()
