import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from enterprise_rag.config.envconfig import EnvSettings
from enterprise_rag.ingestion.ingestion import IngestedPDFSummary
from enterprise_rag.server.app import (
    LocalPDFUploadRequest,
    S3IngestionRequest,
    app,
    ingest_s3_pdfs,
    upload_local_pdfs,
)


class TestUploadLocalPDFsRoute(unittest.IsolatedAsyncioTestCase):
    def test_route_is_registered(self) -> None:
        routes = {
            (route.path, tuple(sorted(route.methods or ())))
            for route in app.routes
            if hasattr(route, "methods")
        }
        self.assertIn(("/documents/upload", ("POST",)), routes)

    @patch("enterprise_rag.scripts.upload_doc.get_s3_client")
    @patch("enterprise_rag.scripts.upload_doc.get_env_setting")
    async def test_upload_single_local_pdf(
        self, mock_get_env_setting: MagicMock, mock_get_s3_client: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(S3_BUCKET="rag-bucket")
        mock_client = MagicMock(name="s3_client")
        mock_get_s3_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = (Path(tmpdir) / "policy.pdf").resolve()
            pdf_path.write_bytes(b"%PDF-1.4 sample")

            response = await upload_local_pdfs(
                LocalPDFUploadRequest(
                    source_path=str(pdf_path),
                    s3_prefix="documents",
                )
            )

            self.assertEqual(response.uploaded_count, 1)
            self.assertEqual(len(response.files), 1)
            self.assertEqual(response.files[0].file_name, "policy.pdf")
            self.assertEqual(response.files[0].title, "policy")
            self.assertEqual(response.files[0].s3_bucket, "rag-bucket")
            self.assertEqual(response.files[0].s3_key, "documents/policy.pdf")
            self.assertTrue(response.files[0].uploaded)
            mock_client.upload_file.assert_called_once()

    async def test_upload_missing_path_returns_404(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            await upload_local_pdfs(
                LocalPDFUploadRequest(source_path="C:/nonexistent/path/file.pdf")
            )
        self.assertEqual(ctx.exception.status_code, 404)

    async def test_upload_non_pdf_returns_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            txt_path = Path(tmpdir) / "notes.txt"
            txt_path.write_text("not a pdf", encoding="utf-8")

            with self.assertRaises(HTTPException) as ctx:
                await upload_local_pdfs(
                    LocalPDFUploadRequest(source_path=str(txt_path))
                )
            self.assertEqual(ctx.exception.status_code, 400)


class TestIngestS3PDFsRoute(unittest.IsolatedAsyncioTestCase):
    def test_route_is_registered(self) -> None:
        routes = {
            (route.path, tuple(sorted(route.methods or ())))
            for route in app.routes
            if hasattr(route, "methods")
        }
        self.assertIn(("/documents/ingest", ("POST",)), routes)

    @patch("enterprise_rag.server.app.ingest_s3_bucket")
    async def test_ingest_s3_pdfs_success(
        self, mock_ingest_s3_bucket: MagicMock
    ) -> None:
        mock_ingest_s3_bucket.return_value = [
            IngestedPDFSummary(
                s3_bucket="rag-bucket",
                s3_key="documents/handbook.pdf",
                file_name="handbook.pdf",
                title="handbook",
                size_bytes=2048,
                page_count=3,
                chunk_count=7,
            ),
            IngestedPDFSummary(
                s3_bucket="rag-bucket",
                s3_key="documents/policy.pdf",
                file_name="policy.pdf",
                title="policy",
                size_bytes=1024,
                page_count=1,
                chunk_count=2,
            ),
        ]

        response = await ingest_s3_pdfs(
            S3IngestionRequest(
                bucket_name="rag-bucket",
                s3_prefix="documents",
                chunk_size=800,
                chunk_overlap=100,
            )
        )

        self.assertEqual(response.ingested_count, 2)
        self.assertEqual(response.total_pages, 4)
        self.assertEqual(response.total_chunks, 9)
        self.assertEqual(len(response.files), 2)
        self.assertEqual(response.files[0].file_name, "handbook.pdf")
        self.assertEqual(response.files[0].s3_key, "documents/handbook.pdf")
        mock_ingest_s3_bucket.assert_called_once_with(
            bucket_name="rag-bucket",
            s3_prefix="documents",
            s3_keys=None,
            chunk_size=800,
            chunk_overlap=100,
        )

    @patch("enterprise_rag.server.app.ingest_s3_bucket")
    async def test_ingest_s3_pdfs_accepts_default_empty_payload(
        self, mock_ingest_s3_bucket: MagicMock
    ) -> None:
        mock_ingest_s3_bucket.return_value = []

        response = await ingest_s3_pdfs()

        self.assertEqual(response.ingested_count, 0)
        self.assertEqual(response.total_pages, 0)
        self.assertEqual(response.total_chunks, 0)
        self.assertEqual(response.files, [])
        mock_ingest_s3_bucket.assert_called_once_with(
            bucket_name=None,
            s3_prefix="",
            s3_keys=None,
            chunk_size=1000,
            chunk_overlap=200,
        )

    @patch("enterprise_rag.server.app.ingest_s3_bucket")
    async def test_ingest_s3_pdfs_value_error_returns_400(
        self, mock_ingest_s3_bucket: MagicMock
    ) -> None:
        mock_ingest_s3_bucket.side_effect = ValueError("S3 bucket is not configured.")

        with self.assertRaises(HTTPException) as ctx:
            await ingest_s3_pdfs(S3IngestionRequest())

        self.assertEqual(ctx.exception.status_code, 400)

    @patch("enterprise_rag.server.app.ingest_s3_bucket")
    async def test_ingest_s3_pdfs_unexpected_error_returns_500(
        self, mock_ingest_s3_bucket: MagicMock
    ) -> None:
        mock_ingest_s3_bucket.side_effect = RuntimeError("S3 unavailable")

        with self.assertRaises(HTTPException) as ctx:
            await ingest_s3_pdfs(S3IngestionRequest())

        self.assertEqual(ctx.exception.status_code, 500)


if __name__ == "__main__":
    unittest.main()
