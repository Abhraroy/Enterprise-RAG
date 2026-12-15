import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from enterprise_rag.config.envconfig import EnvSettings
from enterprise_rag.infra.sqs_consumer import (
    S3ObjectEvent,
    parse_sqs_message,
    poll_once,
    trigger_ingestion_pipeline,
)
from enterprise_rag.ingestion.load_S3_docs import DownloadedS3PDF


class TestSQSConsumer(unittest.TestCase):
    def test_parse_s3_event_notification(self) -> None:
        message = {
            "MessageId": "msg-1",
            "Body": json.dumps(
                {
                    "Records": [
                        {
                            "eventName": "ObjectCreated:Put",
                            "s3": {
                                "bucket": {"name": "rag-bucket"},
                                "object": {
                                    "key": "documents/q1+report%202026.pdf",
                                    "size": 1024,
                                },
                            },
                        }
                    ]
                }
            ),
        }

        events = parse_sqs_message(message)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].bucket, "rag-bucket")
        self.assertEqual(events[0].key, "documents/q1 report 2026.pdf")
        self.assertEqual(events[0].size, 1024)
        self.assertEqual(events[0].event_name, "ObjectCreated:Put")
        self.assertEqual(events[0].message_id, "msg-1")

    def test_parse_direct_json_payload(self) -> None:
        message = {
            "MessageId": "msg-2",
            "Body": json.dumps(
                {"s3_bucket": "rag-bucket", "s3_key": "documents/guide.pdf"}
            ),
        }

        events = parse_sqs_message(message)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].bucket, "rag-bucket")
        self.assertEqual(events[0].key, "documents/guide.pdf")

    def test_parse_s3_test_event_returns_empty(self) -> None:
        message = {
            "MessageId": "msg-test",
            "Body": json.dumps({"Event": "s3:TestEvent", "Bucket": "rag-bucket"}),
        }
        self.assertEqual(parse_sqs_message(message), [])

    @patch("enterprise_rag.infra.sqs_consumer.get_env_setting")
    def test_poll_once_processes_batch_and_deletes_messages(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            SQS_URL="https://sqs.us-east-1.amazonaws.com/123456789012/rag-queue"
        )
        mock_client = MagicMock(name="sqs_client")
        mock_client.receive_message.return_value = {
            "Messages": [
                {
                    "MessageId": "msg-1",
                    "ReceiptHandle": "receipt-1",
                    "Body": json.dumps(
                        {
                            "Records": [
                                {
                                    "eventName": "ObjectCreated:Put",
                                    "s3": {
                                        "bucket": {"name": "rag-bucket"},
                                        "object": {"key": "documents/a.pdf", "size": 50},
                                    },
                                }
                            ]
                        }
                    ),
                },
                {
                    "MessageId": "msg-2",
                    "ReceiptHandle": "receipt-2",
                    "Body": json.dumps(
                        {"s3_bucket": "rag-bucket", "s3_key": "documents/b.pdf"}
                    ),
                },
            ]
        }

        received_batches: list[list[S3ObjectEvent]] = []
        count = poll_once(sqs_client=mock_client, handler=received_batches.append)

        self.assertEqual(count, 2)
        self.assertEqual(len(received_batches), 1)
        self.assertEqual(
            [event.key for event in received_batches[0]],
            ["documents/a.pdf", "documents/b.pdf"],
        )
        self.assertEqual(mock_client.delete_message.call_count, 2)
        mock_client.delete_message.assert_any_call(
            QueueUrl="https://sqs.us-east-1.amazonaws.com/123456789012/rag-queue",
            ReceiptHandle="receipt-1",
        )
        mock_client.delete_message.assert_any_call(
            QueueUrl="https://sqs.us-east-1.amazonaws.com/123456789012/rag-queue",
            ReceiptHandle="receipt-2",
        )

    @patch("enterprise_rag.infra.sqs_consumer.get_env_setting")
    def test_poll_once_does_not_delete_on_handler_error(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            SQS_URL="https://sqs.us-east-1.amazonaws.com/123456789012/rag-queue"
        )
        mock_client = MagicMock(name="sqs_client")
        mock_client.receive_message.return_value = {
            "Messages": [
                {
                    "MessageId": "msg-fail",
                    "ReceiptHandle": "receipt-fail",
                    "Body": json.dumps(
                        {"s3_bucket": "rag-bucket", "s3_key": "documents/bad.pdf"}
                    ),
                }
            ]
        }

        def failing_handler(_events: list[S3ObjectEvent]) -> None:
            raise RuntimeError("ingestion failed")

        count = poll_once(sqs_client=mock_client, handler=failing_handler)

        self.assertEqual(count, 0)
        mock_client.delete_message.assert_not_called()

    @patch("enterprise_rag.infra.sqs_consumer.get_env_setting")
    def test_poll_once_raises_without_queue_url(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(SQS_URL="")
        with self.assertRaises(ValueError):
            poll_once(sqs_client=MagicMock())

    @patch("enterprise_rag.infra.sqs_consumer.clear_temp_dir")
    @patch("enterprise_rag.infra.sqs_consumer.chunk_documents")
    @patch("enterprise_rag.infra.sqs_consumer.load_document")
    @patch("enterprise_rag.infra.sqs_consumer.load_docs")
    def test_trigger_ingestion_pipeline_loads_chunks_and_cleans_up(
        self,
        mock_load_docs: MagicMock,
        mock_load_document: MagicMock,
        mock_chunk_documents: MagicMock,
        mock_clear_temp_dir: MagicMock,
    ) -> None:
        temp_dir = Path("C:/fake/.tmp/s3_downloads/enterprise_rag_s3_123")
        pdf = DownloadedS3PDF(
            bucket="rag-bucket",
            key="documents/handbook.pdf",
            file_name="handbook.pdf",
            title="handbook",
            local_path=temp_dir / "documents" / "handbook.pdf",
            size_bytes=2048,
            download_dir=temp_dir,
        )
        pages = [Document(page_content="page text", metadata={"page": 0})]
        chunks = [Document(page_content="chunk 1", metadata={"page": 0})]

        mock_load_docs.return_value = [pdf]
        mock_load_document.return_value = pages
        mock_chunk_documents.return_value = chunks

        events = [S3ObjectEvent(bucket="rag-bucket", key="documents/handbook.pdf")]
        trigger_ingestion_pipeline(events)

        mock_load_docs.assert_called_once_with(events)
        mock_load_document.assert_called_once_with(pdf)
        mock_chunk_documents.assert_called_once_with(pages)
        mock_clear_temp_dir.assert_called_once_with(temp_dir)

    @patch("enterprise_rag.infra.sqs_consumer.clear_temp_dir")
    @patch("enterprise_rag.infra.sqs_consumer.load_document")
    @patch("enterprise_rag.infra.sqs_consumer.load_docs")
    def test_trigger_ingestion_pipeline_cleans_up_on_error(
        self,
        mock_load_docs: MagicMock,
        mock_load_document: MagicMock,
        mock_clear_temp_dir: MagicMock,
    ) -> None:
        temp_dir = Path("C:/fake/.tmp/s3_downloads/enterprise_rag_s3_456")
        pdf = DownloadedS3PDF(
            bucket="rag-bucket",
            key="documents/corrupt.pdf",
            file_name="corrupt.pdf",
            title="corrupt",
            local_path=temp_dir / "documents" / "corrupt.pdf",
            size_bytes=100,
            download_dir=temp_dir,
        )
        mock_load_docs.return_value = [pdf]
        mock_load_document.side_effect = RuntimeError("parse error")

        with self.assertRaisesRegex(RuntimeError, "parse error"):
            trigger_ingestion_pipeline(
                [S3ObjectEvent(bucket="rag-bucket", key="documents/corrupt.pdf")]
            )

        mock_clear_temp_dir.assert_called_once_with(temp_dir)


if __name__ == "__main__":
    unittest.main()
