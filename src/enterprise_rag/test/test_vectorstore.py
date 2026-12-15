import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from enterprise_rag.ingestion.vectorstore import (
    create_vector_store,
    get_retriever,
    upsert_documents,
)


class TestVectorStore(unittest.TestCase):
    @patch("enterprise_rag.ingestion.vectorstore.get_vector_store")
    @patch("enterprise_rag.ingestion.vectorstore.get_bedrock_embeddings")
    def test_create_vector_store_wires_bedrock_embeddings_and_pinecone(
        self,
        mock_get_bedrock_embeddings: MagicMock,
        mock_get_vector_store: MagicMock,
    ) -> None:
        mock_embeddings = MagicMock(name="bedrock_embeddings")
        mock_store = MagicMock(name="pinecone_vector_store")
        mock_get_bedrock_embeddings.return_value = mock_embeddings
        mock_get_vector_store.return_value = mock_store

        result = create_vector_store(
            index_name="rag-index",
            namespace="tenant-a",
            embedding_model_id="amazon.titan-embed-text-v2:0",
        )

        self.assertIs(result, mock_store)
        mock_get_bedrock_embeddings.assert_called_once_with(
            model_id="amazon.titan-embed-text-v2:0"
        )
        mock_get_vector_store.assert_called_once_with(
            embedding=mock_embeddings,
            index_name="rag-index",
            namespace="tenant-a",
            create_if_missing=True,
            pc=None,
        )

    def test_upsert_documents_batches_and_returns_ids(self) -> None:
        mock_store = MagicMock(name="pinecone_vector_store")
        mock_store.add_documents.side_effect = [["id-1", "id-2"], ["id-3"]]
        docs = [
            Document(page_content="chunk 1"),
            Document(page_content="chunk 2"),
            Document(page_content="chunk 3"),
        ]

        ids = upsert_documents(
            docs,
            vector_store=mock_store,
            ids=["id-1", "id-2", "id-3"],
            batch_size=2,
        )

        self.assertEqual(ids, ["id-1", "id-2", "id-3"])
        self.assertEqual(mock_store.add_documents.call_count, 2)
        mock_store.add_documents.assert_any_call(docs[:2], ids=["id-1", "id-2"])
        mock_store.add_documents.assert_any_call(docs[2:], ids=["id-3"])

    def test_upsert_documents_empty_returns_empty_list(self) -> None:
        mock_store = MagicMock(name="pinecone_vector_store")
        self.assertEqual(upsert_documents([], vector_store=mock_store), [])
        mock_store.add_documents.assert_not_called()

    def test_upsert_documents_validates_batch_size_and_ids_length(self) -> None:
        docs = [Document(page_content="chunk 1")]
        with self.assertRaises(ValueError):
            upsert_documents(docs, vector_store=MagicMock(), batch_size=0)
        with self.assertRaises(ValueError):
            upsert_documents(
                docs, vector_store=MagicMock(), ids=["id-1", "id-2"]
            )

    @patch("enterprise_rag.ingestion.vectorstore.create_vector_store")
    def test_get_retriever_creates_store_and_returns_retriever(
        self, mock_create_vector_store: MagicMock
    ) -> None:
        mock_store = MagicMock(name="pinecone_vector_store")
        mock_retriever = MagicMock(name="retriever")
        mock_store.as_retriever.return_value = mock_retriever
        mock_create_vector_store.return_value = mock_store

        result = get_retriever(
            index_name="rag-index",
            namespace="tenant-a",
            search_type="mmr",
            k=6,
            search_kwargs={"filter": {"tenant_id": "t1"}},
        )

        self.assertIs(result, mock_retriever)
        mock_create_vector_store.assert_called_once_with(
            index_name="rag-index",
            namespace="tenant-a",
            embedding_model_id=None,
            create_if_missing=True,
            embeddings=None,
            pc=None,
        )
        mock_store.as_retriever.assert_called_once_with(
            search_type="mmr",
            search_kwargs={"filter": {"tenant_id": "t1"}, "k": 6},
        )

    def test_get_retriever_uses_existing_store_and_validates_k(self) -> None:
        mock_store = MagicMock(name="pinecone_vector_store")
        mock_retriever = MagicMock(name="retriever")
        mock_store.as_retriever.return_value = mock_retriever

        result = get_retriever(vector_store=mock_store)

        self.assertIs(result, mock_retriever)
        mock_store.as_retriever.assert_called_once_with(
            search_type="similarity",
            search_kwargs={"k": 4},
        )

        with self.assertRaises(ValueError):
            get_retriever(vector_store=mock_store, k=0)


if __name__ == "__main__":
    unittest.main()
