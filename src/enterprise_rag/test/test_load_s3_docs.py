import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from enterprise_rag.config.envconfig import EnvSettings
from enterprise_rag.infra.sqs_consumer import S3ObjectEvent, trigger_ingestion_pipeline
from enterprise_rag.ingestion.load_S3_docs import (
    DownloadedS3PDF,
    PROJECT_ROOT,
    TEMP_DIR_PREFIX,
    clear_temp_dir,
    list_s3_pdf_keys,
    load_docs,
    load_docs_from_bucket,
)


class TestLoadS3Docs(unittest.TestCase):
    def test_load_docs_downloads_pdf_batch_and_skips_non_pdf(self) -> None:
        mock_client = MagicMock(name="s3_client")

        def fake_download_file(_bucket: str, _key: str, filename: str) -> None:
            Path(filename).write_bytes(b"%PDF-1.4 content")

        mock_client.download_file.side_effect = fake_download_file

        events = [
            S3ObjectEvent(bucket="rag-bucket", key="documents/finance/q1.pdf"),
            S3ObjectEvent(bucket="rag-bucket", key="documents/notes.txt"),
            S3ObjectEvent(bucket="rag-bucket", key="documents/policy.PDF"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            downloaded = load_docs(events, download_dir=tmpdir, s3_client=mock_client)

            self.assertEqual(len(downloaded), 2)
            self.assertTrue(all(isinstance(doc, DownloadedS3PDF) for doc in downloaded))
            self.assertEqual(mock_client.download_file.call_count, 2)

            self.assertEqual(downloaded[0].file_name, "q1.pdf")
            self.assertEqual(downloaded[0].title, "q1")
            self.assertEqual(downloaded[0].size_bytes, len(b"%PDF-1.4 content"))
            self.assertTrue(downloaded[0].local_path.exists())

            self.assertEqual(downloaded[1].file_name, "policy.PDF")
            self.assertTrue(downloaded[1].local_path.exists())

    def test_load_docs_empty_batch(self) -> None:
        mock_client = MagicMock(name="s3_client")
        self.assertEqual(load_docs([], s3_client=mock_client), [])
        mock_client.download_file.assert_not_called()

    @patch("enterprise_rag.infra.sqs_consumer.load_docs")
    def test_trigger_ingestion_pipeline_calls_load_docs_with_batch(
        self, mock_load_docs: MagicMock
    ) -> None:
        mock_load_docs.return_value = []
        events = [
            S3ObjectEvent(bucket="rag-bucket", key="documents/a.pdf"),
            S3ObjectEvent(bucket="rag-bucket", key="documents/b.pdf"),
        ]

        trigger_ingestion_pipeline(events)

        mock_load_docs.assert_called_once_with(events)

    def test_clear_temp_dir_removes_specific_directory_inside_project(self) -> None:
        base_dir = PROJECT_ROOT / ".tmp" / "test_clear_specific"
        base_dir.mkdir(parents=True, exist_ok=True)
        try:
            temp_dir = Path(tempfile.mkdtemp(prefix=TEMP_DIR_PREFIX, dir=base_dir))
            (temp_dir / "sample.pdf").write_bytes(b"%PDF-1.4")

            removed = clear_temp_dir(temp_dir)

            self.assertEqual(removed, 1)
            self.assertFalse(temp_dir.exists())
            self.assertEqual(clear_temp_dir(temp_dir), 0)
        finally:
            if base_dir.exists():
                clear_temp_dir(base_dir)

    def test_clear_temp_dir_removes_all_prefixed_directories_inside_project(
        self,
    ) -> None:
        fake_temp_root = PROJECT_ROOT / ".tmp" / "test_clear_all"
        fake_temp_root.mkdir(parents=True, exist_ok=True)
        try:
            dir1 = fake_temp_root / f"{TEMP_DIR_PREFIX}one"
            dir2 = fake_temp_root / f"{TEMP_DIR_PREFIX}two"
            other = fake_temp_root / "unrelated_folder"
            for d in (dir1, dir2, other):
                d.mkdir(exist_ok=True)
                (d / "file.pdf").write_bytes(b"%PDF-1.4")

            with patch(
                "enterprise_rag.ingestion.load_S3_docs.DEFAULT_TEMP_ROOT",
                fake_temp_root,
            ):
                removed = clear_temp_dir()

            self.assertEqual(removed, 2)
            self.assertFalse(dir1.exists())
            self.assertFalse(dir2.exists())
            self.assertTrue(other.exists())
        finally:
            if fake_temp_root.exists():
                clear_temp_dir(fake_temp_root)

    def test_clear_temp_dir_refuses_outside_project_and_project_root(self) -> None:
        with tempfile.TemporaryDirectory() as outside_dir:
            outside_path = Path(outside_dir)
            with self.assertRaises(ValueError):
                clear_temp_dir(outside_path)
            self.assertTrue(outside_path.exists())

        with self.assertRaises(ValueError):
            clear_temp_dir(PROJECT_ROOT)

    @patch("enterprise_rag.ingestion.load_S3_docs.get_env_setting")
    def test_list_s3_pdf_keys_paginates_and_filters_pdfs(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(S3_BUCKET="rag-bucket")
        mock_client = MagicMock(name="s3_client")
        mock_client.list_objects_v2.side_effect = [
            {
                "Contents": [
                    {"Key": "documents/a.pdf"},
                    {"Key": "documents/readme.txt"},
                ],
                "IsTruncated": True,
                "NextContinuationToken": "token-2",
            },
            {
                "Contents": [
                    {"Key": "documents/b.PDF"},
                ],
                "IsTruncated": False,
            },
        ]

        bucket, keys = list_s3_pdf_keys(s3_prefix="/documents", s3_client=mock_client)

        self.assertEqual(bucket, "rag-bucket")
        self.assertEqual(keys, ["documents/a.pdf", "documents/b.PDF"])
        self.assertEqual(mock_client.list_objects_v2.call_count, 2)
        mock_client.list_objects_v2.assert_any_call(
            Bucket="rag-bucket", Prefix="documents"
        )
        mock_client.list_objects_v2.assert_any_call(
            Bucket="rag-bucket",
            Prefix="documents",
            ContinuationToken="token-2",
        )

    @patch("enterprise_rag.ingestion.load_S3_docs.get_env_setting")
    def test_list_s3_pdf_keys_raises_without_bucket(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(S3_BUCKET="")
        with self.assertRaises(ValueError):
            list_s3_pdf_keys(s3_client=MagicMock())

    @patch("enterprise_rag.ingestion.load_S3_docs.get_env_setting")
    def test_load_docs_from_bucket_downloads_listed_pdfs(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(S3_BUCKET="rag-bucket")
        mock_client = MagicMock(name="s3_client")
        mock_client.list_objects_v2.return_value = {
            "Contents": [
                {"Key": "documents/handbook.pdf"},
                {"Key": "documents/ignore.txt"},
            ],
            "IsTruncated": False,
        }

        def fake_download_file(_bucket: str, _key: str, filename: str) -> None:
            Path(filename).write_bytes(b"%PDF-1.4 content")

        mock_client.download_file.side_effect = fake_download_file

        with tempfile.TemporaryDirectory() as tmpdir:
            downloaded = load_docs_from_bucket(
                s3_prefix="documents",
                download_dir=tmpdir,
                s3_client=mock_client,
            )

            self.assertEqual(len(downloaded), 1)
            self.assertEqual(downloaded[0].bucket, "rag-bucket")
            self.assertEqual(downloaded[0].key, "documents/handbook.pdf")
            self.assertTrue(downloaded[0].local_path.exists())

    def test_load_docs_from_bucket_with_explicit_keys(self) -> None:
        mock_client = MagicMock(name="s3_client")

        def fake_download_file(_bucket: str, _key: str, filename: str) -> None:
            Path(filename).write_bytes(b"%PDF-1.4 explicit")

        mock_client.download_file.side_effect = fake_download_file

        with tempfile.TemporaryDirectory() as tmpdir:
            downloaded = load_docs_from_bucket(
                bucket_name="custom-bucket",
                s3_keys=["/documents/spec.pdf"],
                download_dir=tmpdir,
                s3_client=mock_client,
            )

            self.assertEqual(len(downloaded), 1)
            self.assertEqual(downloaded[0].bucket, "custom-bucket")
            self.assertEqual(downloaded[0].key, "documents/spec.pdf")
            mock_client.list_objects_v2.assert_not_called()


if __name__ == "__main__":
    unittest.main()
