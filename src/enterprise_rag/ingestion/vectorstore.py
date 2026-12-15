import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_pinecone import PineconeVectorStore

from enterprise_rag.infra.bedrock import get_bedrock_embeddings
from enterprise_rag.infra.pineconeClient import (
    ensure_index_exists,
    get_pinecone_client,
    get_pinecone_index,
    get_vector_store,
)

logger = logging.getLogger(__name__)


def create_vector_store(
    index_name: str | None = None,
    namespace: str | None = None,
    embedding_model_id: str | None = None,
    create_if_missing: bool = True,
    embeddings: Embeddings | None = None,
    pc: Any = None,
) -> PineconeVectorStore:
    """Create a PineconeVectorStore configured with Bedrock embeddings."""
    embedding_client = (
        embeddings
        if embeddings is not None
        else get_bedrock_embeddings(model_id=embedding_model_id)
    )
    return get_vector_store(
        embedding=embedding_client,
        index_name=index_name,
        namespace=namespace,
        create_if_missing=create_if_missing,
        pc=pc,
    )


def upsert_documents(
    documents: list[Document],
    *,
    vector_store: PineconeVectorStore | None = None,
    ids: list[str] | None = None,
    batch_size: int = 100,
    index_name: str | None = None,
    namespace: str | None = None,
    embedding_model_id: str | None = None,
) -> list[str]:
    """Embed and upsert LangChain Documents into the Pinecone vector store in batches."""
    if not documents:
        return []
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")
    if ids is not None and len(ids) != len(documents):
        raise ValueError("ids length must match documents length.")

    store = (
        vector_store
        if vector_store is not None
        else create_vector_store(
            index_name=index_name,
            namespace=namespace,
            embedding_model_id=embedding_model_id,
        )
    )

    upserted_ids: list[str] = []
    for start in range(0, len(documents), batch_size):
        end = start + batch_size
        batch_docs = documents[start:end]
        batch_ids = ids[start:end] if ids is not None else None
        if batch_ids is not None:
            added = store.add_documents(batch_docs, ids=batch_ids)
        else:
            added = store.add_documents(batch_docs)
        upserted_ids.extend(added)

    logger.info(
        "Upserted %d document chunk(s) into Pinecone vector store.",
        len(upserted_ids),
    )
    return upserted_ids


def get_retriever(
    *,
    vector_store: PineconeVectorStore | None = None,
    search_type: str = "similarity",
    k: int = 10,
    search_kwargs: dict[str, Any] | None = None,
    index_name: str | None = None,
    namespace: str | None = None,
    embedding_model_id: str | None = None,
    create_if_missing: bool = True,
    embeddings: Embeddings | None = None,
    pc: Any = None,
) -> VectorStoreRetriever:
    """Return a LangChain retriever backed by the Pinecone vector store."""
    if k <= 0:
        raise ValueError("k must be greater than 0.")

    store = (
        vector_store
        if vector_store is not None
        else create_vector_store(
            index_name=index_name,
            namespace=namespace,
            embedding_model_id=embedding_model_id,
            create_if_missing=create_if_missing,
            embeddings=embeddings,
            pc=pc,
        )
    )

    merged_search_kwargs: dict[str, Any] = dict(search_kwargs or {})
    merged_search_kwargs.setdefault("k", k)

    return store.as_retriever(
        search_type=search_type,
        search_kwargs=merged_search_kwargs,
    )


__all__ = [
    "create_vector_store",
    "ensure_index_exists",
    "get_pinecone_client",
    "get_pinecone_index",
    "get_retriever",
    "get_vector_store",
    "upsert_documents",
]
