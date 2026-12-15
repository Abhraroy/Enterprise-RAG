import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from enterprise_rag.config.envconfig import EnvSettings
from enterprise_rag.ingestion.scanner import PDFFile
from enterprise_rag.scripts.upload_doc import (
    UploadedPDF,
    build_s3_key,
    upload_pdf_to_s3,
    upload_pdfs_from_source,
)


class TestUploadDoc(unittest.TestCase):
    def test_build_s3_key_with_and_without_prefix(self) -> None:
        rel = Path("finance") / "q1_report.pdf"
        self.assertEqual(build_s3_key(rel), "finance/q1_report.pdf")
        self.assertEqual(build_s3_key(rel, s3_prefix="documents"), "documents/finance/q1_report.pdf")
        self.assertEqual(build_s3_key(rel, s3_prefix="/documents/"), "documents/finance/q1_report.pdf")

    @patch("enterprise_rag.scripts.upload_doc.get_env_setting")
    def test_upload_pdf_to_s3_uploads_and_returns_result(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(S3_BUCKET="my-enterprise-bucket")
        mock_client = MagicMock(name="s3_client")

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "guide.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 guide")
            pdf = PDFFile(
                file_path=pdf_path,
                relative_path=Path("guide.pdf"),
                file_name="guide.pdf",
                title="guide",
                size_bytes=pdf_path.stat().st_size,
            )

            uploaded = upload_pdf_to_s3(pdf, s3_prefix="documents", s3_client=mock_client)

            self.assertIsInstance(uploaded, UploadedPDF)
            self.assertTrue(uploaded.uploaded)
            self.assertEqual(uploaded.s3_bucket, "my-enterprise-bucket")
            self.assertEqual(uploaded.s3_key, "documents/guide.pdf")
            mock_client.upload_file.assert_called_once_with(
                str(pdf_path),
                "my-enterprise-bucket",
                "documents/guide.pdf",
                ExtraArgs={"ContentType": "application/pdf"},
            )

    @patch("enterprise_rag.scripts.upload_doc.get_env_setting")
    def test_upload_pdf_to_s3_raises_without_bucket(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(S3_BUCKET="")
        pdf = PDFFile(
            file_path=Path("guide.pdf"),
            relative_path=Path("guide.pdf"),
            file_name="guide.pdf",
            title="guide",
            size_bytes=10,
        )
        with self.assertRaises(ValueError):
            upload_pdf_to_s3(pdf, s3_client=MagicMock())

    @patch("enterprise_rag.scripts.upload_doc.get_s3_client")
    @patch("enterprise_rag.scripts.upload_doc.get_env_setting")
    def test_upload_pdfs_from_directory_end_to_end(
        self, mock_get_env_setting: MagicMock, mock_get_s3_client: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(S3_BUCKET="rag-bucket")
        mock_client = MagicMock(name="s3_client")
        mock_get_s3_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.pdf").write_bytes(b"%PDF-1.4 a")
            sub = root / "sub"
            sub.mkdir()
            (sub / "b.pdf").write_bytes(b"%PDF-1.4 b")

            uploaded = upload_pdfs_from_source(root, s3_prefix="uploads")

            self.assertEqual(len(uploaded), 2)
            self.assertTrue(all(item.uploaded for item in uploaded))
            self.assertEqual(mock_client.upload_file.call_count, 2)
            keys = {item.s3_key for item in uploaded}
            self.assertEqual(keys, {"uploads/a.pdf", "uploads/sub/b.pdf"})

    @patch("enterprise_rag.scripts.upload_doc.get_s3_client")
    @patch("enterprise_rag.scripts.upload_doc.get_env_setting")
    def test_upload_pdfs_from_single_file_end_to_end(
        self, mock_get_env_setting: MagicMock, mock_get_s3_client: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(S3_BUCKET="rag-bucket")
        mock_client = MagicMock(name="s3_client")
        mock_get_s3_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = (Path(tmpdir) / "single.pdf").resolve()
            pdf_path.write_bytes(b"%PDF-1.4 single")

            uploaded = upload_pdfs_from_source(pdf_path, s3_prefix="uploads")

            self.assertEqual(len(uploaded), 1)
            self.assertEqual(uploaded[0].s3_key, "uploads/single.pdf")
            mock_client.upload_file.assert_called_once_with(
                str(pdf_path),
                "rag-bucket",
                "uploads/single.pdf",
                ExtraArgs={"ContentType": "application/pdf"},
            )


if __name__ == "__main__":
    unittest.main()
