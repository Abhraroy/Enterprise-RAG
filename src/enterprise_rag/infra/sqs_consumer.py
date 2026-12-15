import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote_plus

from enterprise_rag.config.envconfig import get_env_setting
from enterprise_rag.infra.sqs_client import get_sqs_client
from enterprise_rag.ingestion.ingestion import chunk_documents, load_document
from enterprise_rag.ingestion.load_S3_docs import clear_temp_dir, load_docs

logger = logging.getLogger(__name__)


@dataclass
class S3ObjectEvent:
    """Represents an S3 object event extracted from an SQS message."""

    bucket: str
    key: str
    size: int | None = None
    event_name: str | None = None
    message_id: str | None = None
    raw_body: dict[str, Any] | None = None


def parse_sqs_message(message: dict[str, Any]) -> list[S3ObjectEvent]:
    """Parse an SQS message body into one or more S3ObjectEvent instances.

    Supports:
    - Standard S3 -> SQS event notifications (`{"Records": [...]}`)
    - Direct JSON payloads (`{"s3_bucket": "...", "s3_key": "..."}` or `{"bucket": "...", "key": "..."}`)
    - Ignores S3 test notifications (`{"Event": "s3:TestEvent"}`)
    """
    raw_body_str = message.get("Body", "")
    message_id = message.get("MessageId")
    body = json.loads(raw_body_str)

    if body.get("Event") == "s3:TestEvent":
        logger.info("Ignoring S3 test event (MessageId=%s).", message_id)
        return []

    events: list[S3ObjectEvent] = []

    if "Records" in body and isinstance(body["Records"], list):
        for record in body["Records"]:
            s3_info = record.get("s3", {})
            bucket = s3_info.get("bucket", {}).get("name")
            raw_key = s3_info.get("object", {}).get("key")
            if not bucket or not raw_key:
                continue

            events.append(
                S3ObjectEvent(
                    bucket=bucket,
                    key=unquote_plus(raw_key),
                    size=s3_info.get("object", {}).get("size"),
                    event_name=record.get("eventName"),
                    message_id=message_id,
                    raw_body=body,
                )
            )
        return events

    bucket = body.get("s3_bucket") or body.get("bucket")
    key = body.get("s3_key") or body.get("key")
    if bucket and key:
        events.append(
            S3ObjectEvent(
                bucket=bucket,
                key=unquote_plus(key),
                size=body.get("size"),
                event_name=body.get("event_name"),
                message_id=message_id,
                raw_body=body,
            )
        )
        return events

    raise ValueError(
        f"Unsupported SQS message payload (MessageId={message_id}): {body}"
    )


def trigger_ingestion_pipeline(events: list[S3ObjectEvent]) -> None:
    """Invoke the document ingestion pipeline for a batch of received S3 object events."""
    logger.info("Received batch of %d S3 event(s).", len(events))
    for event in events:
        logger.info(
            " - s3://%s/%s (event=%s, message_id=%s)",
            event.bucket,
            event.key,
            event.event_name,
            event.message_id,
        )

    downloaded_docs = load_docs(events)
    logger.info("Downloaded %d PDF(s) from S3.", len(downloaded_docs))

    if not downloaded_docs:
        return

    try:
        total_chunks = 0
        for pdf in downloaded_docs:
            pages = load_document(pdf)
            chunks = chunk_documents(pages)
            total_chunks += len(chunks)
            logger.info(
                "Chunked s3://%s/%s: %d page(s) -> %d chunk(s).",
                pdf.bucket,
                pdf.key,
                len(pages),
                len(chunks),
            )
            # =================================================================
            # TODO: Pass `chunks` to embedding + vector indexing once implemented.
            # =================================================================

        logger.info(
            "Finished chunking %d PDF(s) into %d total chunk(s).",
            len(downloaded_docs),
            total_chunks,
        )
    finally:
        temp_dirs = {
            doc.download_dir for doc in downloaded_docs if doc.download_dir is not None
        }
        for temp_dir in temp_dirs:
            clear_temp_dir(temp_dir)


def poll_once(
    queue_url: str | None = None,
    sqs_client: Any = None,
    max_messages: int = 10,
    wait_time_seconds: int = 20,
    visibility_timeout: int | None = None,
    handler: Callable[[list[S3ObjectEvent]], None] | None = None,
) -> int:
    """Receive and process a single batch of messages from SQS.

    All parsed S3ObjectEvents from the received messages are passed together as a
    single batch to `handler` (default: `trigger_ingestion_pipeline`).

    Returns the number of SQS messages successfully processed and deleted.
    """
    target_queue_url = queue_url or get_env_setting().SQS_URL
    if not target_queue_url:
        raise ValueError(
            "SQS queue URL is not configured. Set SQS_URL in .env or pass queue_url."
        )

    client = sqs_client if sqs_client is not None else get_sqs_client()
    event_handler = handler if handler is not None else trigger_ingestion_pipeline

    receive_kwargs: dict[str, Any] = {
        "QueueUrl": target_queue_url,
        "MaxNumberOfMessages": max_messages,
        "WaitTimeSeconds": wait_time_seconds,
    }
    if visibility_timeout is not None:
        receive_kwargs["VisibilityTimeout"] = visibility_timeout

    response = client.receive_message(**receive_kwargs)
    messages = response.get("Messages", [])
    if not messages:
        return 0

    batch_events: list[S3ObjectEvent] = []
    batch_receipt_handles: list[str | None] = []
    ignored_receipt_handles: list[str | None] = []

    for message in messages:
        message_id = message.get("MessageId")
        receipt_handle = message.get("ReceiptHandle")

        try:
            events = parse_sqs_message(message)
        except Exception:
            logger.exception(
                "Failed to parse SQS message (MessageId=%s); leaving in queue for retry.",
                message_id,
            )
            continue

        if not events:
            ignored_receipt_handles.append(receipt_handle)
        else:
            batch_events.extend(events)
            batch_receipt_handles.append(receipt_handle)

    processed_count = 0

    for receipt_handle in ignored_receipt_handles:
        if receipt_handle:
            client.delete_message(
                QueueUrl=target_queue_url,
                ReceiptHandle=receipt_handle,
            )
        processed_count += 1

    if batch_events:
        try:
            event_handler(batch_events)
        except Exception:
            logger.exception(
                "Failed to process batch of %d S3 event(s); leaving %d message(s) in queue for retry.",
                len(batch_events),
                len(batch_receipt_handles),
            )
            return processed_count

        for receipt_handle in batch_receipt_handles:
            if receipt_handle:
                client.delete_message(
                    QueueUrl=target_queue_url,
                    ReceiptHandle=receipt_handle,
                )
            processed_count += 1

    return processed_count


def run_consumer(
    queue_url: str | None = None,
    sqs_client: Any = None,
    max_messages: int = 10,
    wait_time_seconds: int = 20,
    visibility_timeout: int | None = None,
    error_backoff_seconds: float = 5.0,
    handler: Callable[[list[S3ObjectEvent]], None] | None = None,
) -> None:
    """Continuously long-poll SQS and dispatch received S3 events to the ingestion pipeline."""
    target_queue_url = queue_url or get_env_setting().SQS_URL
    if not target_queue_url:
        raise ValueError(
            "SQS queue URL is not configured. Set SQS_URL in .env or pass queue_url."
        )

    client = sqs_client if sqs_client is not None else get_sqs_client()
    logger.info("Starting SQS consumer for queue: %s", target_queue_url)

    try:
        while True:
            try:
                poll_once(
                    queue_url=target_queue_url,
                    sqs_client=client,
                    max_messages=max_messages,
                    wait_time_seconds=wait_time_seconds,
                    visibility_timeout=visibility_timeout,
                    handler=handler,
                )
            except Exception:
                logger.exception(
                    "Error polling SQS queue; retrying in %.1f seconds.",
                    error_backoff_seconds,
                )
                time.sleep(error_backoff_seconds)
    except KeyboardInterrupt:
        logger.info("SQS consumer stopped by user.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_consumer()
