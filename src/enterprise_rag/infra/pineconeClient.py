import logging
import time
from functools import lru_cache
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from enterprise_rag.config.envconfig import get_env_setting

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_pinecone_client() -> Pinecone:
    """Return a cached Pinecone client configured from environment settings."""
    settings = get_env_setting()
    if not settings.PINECONE_API_KEY:
        raise ValueError(
            "Pinecone API key is not configured. Set PINECONE_API_KEY in .env."
        )
    return Pinecone(api_key=settings.PINECONE_API_KEY)


def _is_index_ready(description: Any) -> bool:
    status = (
        description.get("status")
        if isinstance(description, dict)
        else getattr(description, "status", None)
    )
    if isinstance(status, dict):
        return bool(status.get("ready"))
    return bool(getattr(status, "ready", False))


def ensure_index_exists(
    index_name: str | None = None,
    dimension: int | None = None,
    metric: str = "cosine",
    cloud: str | None = None,
    region: str | None = None,
    ready_timeout: int | None = None,
    poll_interval: float = 2.0,
    pc: Pinecone | None = None,
) -> str:
    """Ensure the target Pinecone serverless index exists and is ready."""
    settings = get_env_setting()
    target_index = index_name or settings.PINECONE_INDEX_NAME
    if not target_index:
        raise ValueError(
            "Pinecone index name is not configured. Set PINECONE_INDEX_NAME in .env or pass index_name."
        )

    client = pc if pc is not None else get_pinecone_client()
    if client.has_index(target_index):
        return target_index

    target_dimension = (
        dimension if dimension is not None else settings.EMBEDDING_DIMENSION
    )
    target_cloud = cloud or settings.PINECONE_CLOUD
    target_region = region or settings.PINECONE_REGION
    timeout = (
        ready_timeout
        if ready_timeout is not None
        else settings.PINECONE_READY_TIMEOUT
    )

    if target_dimension <= 0:
        raise ValueError("Embedding dimension must be greater than 0.")
    if not target_cloud or not target_region:
        raise ValueError(
            "Pinecone cloud and region are required to create an index. "
            "Set PINECONE_CLOUD and PINECONE_REGION in .env."
        )

    logger.info(
        "Creating Pinecone index '%s' (dimension=%d, metric=%s, cloud=%s, region=%s).",
        target_index,
        target_dimension,
        metric,
        target_cloud,
        target_region,
    )
    client.create_index(
        name=target_index,
        dimension=target_dimension,
        metric=metric,
        spec=ServerlessSpec(cloud=target_cloud, region=target_region),
    )

    deadline = time.monotonic() + timeout
    while not _is_index_ready(client.describe_index(target_index)):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Pinecone index '{target_index}' did not become ready within {timeout}s."
            )
        time.sleep(poll_interval)

    logger.info("Pinecone index '%s' is ready.", target_index)
    return target_index


def get_pinecone_index(
    index_name: str | None = None,
    create_if_missing: bool = True,
    pc: Pinecone | None = None,
):
    """Return a Pinecone Index handle, optionally creating the index if missing."""
    target_index = index_name or get_env_setting().PINECONE_INDEX_NAME
    if not target_index:
        raise ValueError(
            "Pinecone index name is not configured. Set PINECONE_INDEX_NAME in .env or pass index_name."
        )

    client = pc if pc is not None else get_pinecone_client()
    if create_if_missing:
        ensure_index_exists(index_name=target_index, pc=client)

    return client.Index(target_index)


def get_vector_store(
    embedding: Embeddings,
    index_name: str | None = None,
    namespace: str | None = None,
    create_if_missing: bool = True,
    pc: Pinecone | None = None,
) -> PineconeVectorStore:
    """Create a LangChain PineconeVectorStore backed by the configured Pinecone index."""
    index = get_pinecone_index(
        index_name=index_name,
        create_if_missing=create_if_missing,
        pc=pc,
    )
    return PineconeVectorStore(
        index=index,
        embedding=embedding,
        namespace=namespace,
    )
