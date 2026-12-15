import unittest
from unittest.mock import MagicMock, patch

from enterprise_rag.config.envconfig import EnvSettings
from enterprise_rag.infra.pineconeClient import (
    ensure_index_exists,
    get_pinecone_client,
    get_pinecone_index,
    get_vector_store,
)


class TestPineconeClient(unittest.TestCase):
    def setUp(self) -> None:
        get_pinecone_client.cache_clear()

    def tearDown(self) -> None:
        get_pinecone_client.cache_clear()

    @patch("enterprise_rag.infra.pineconeClient.Pinecone")
    @patch("enterprise_rag.infra.pineconeClient.get_env_setting")
    def test_get_pinecone_client_caches_instance(
        self, mock_get_env_setting: MagicMock, mock_pinecone_cls: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(PINECONE_API_KEY="pc-key")
        sentinel = MagicMock(name="pinecone_client")
        mock_pinecone_cls.return_value = sentinel

        first = get_pinecone_client()
        second = get_pinecone_client()

        self.assertIs(first, sentinel)
        self.assertIs(first, second)
        mock_pinecone_cls.assert_called_once_with(api_key="pc-key")

    @patch("enterprise_rag.infra.pineconeClient.get_env_setting")
    def test_get_pinecone_client_raises_without_api_key(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(PINECONE_API_KEY="")
        with self.assertRaises(ValueError):
            get_pinecone_client()

    @patch("enterprise_rag.infra.pineconeClient.get_env_setting")
    def test_ensure_index_exists_returns_existing_index(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            PINECONE_INDEX_NAME="rag-index"
        )
        mock_pc = MagicMock(name="pinecone_client")
        mock_pc.has_index.return_value = True

        result = ensure_index_exists(pc=mock_pc)

        self.assertEqual(result, "rag-index")
        mock_pc.has_index.assert_called_once_with("rag-index")
        mock_pc.create_index.assert_not_called()

    @patch("enterprise_rag.infra.pineconeClient.time.sleep")
    @patch("enterprise_rag.infra.pineconeClient.get_env_setting")
    def test_ensure_index_exists_creates_and_waits_for_ready(
        self, mock_get_env_setting: MagicMock, mock_sleep: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            PINECONE_INDEX_NAME="rag-index",
            PINECONE_CLOUD="aws",
            PINECONE_REGION="us-east-1",
            EMBEDDING_DIMENSION=1024,
            PINECONE_READY_TIMEOUT=30,
        )
        mock_pc = MagicMock(name="pinecone_client")
        mock_pc.has_index.return_value = False
        mock_pc.describe_index.side_effect = [
            {"status": {"ready": False}},
            {"status": {"ready": True}},
        ]

        result = ensure_index_exists(poll_interval=0.1, pc=mock_pc)

        self.assertEqual(result, "rag-index")
        mock_pc.create_index.assert_called_once()
        kwargs = mock_pc.create_index.call_args.kwargs
        self.assertEqual(kwargs["name"], "rag-index")
        self.assertEqual(kwargs["dimension"], 1024)
        self.assertEqual(kwargs["metric"], "cosine")
        self.assertEqual(kwargs["spec"].cloud, "aws")
        self.assertEqual(kwargs["spec"].region, "us-east-1")
        mock_sleep.assert_called_once_with(0.1)

    @patch("enterprise_rag.infra.pineconeClient.time.monotonic")
    @patch("enterprise_rag.infra.pineconeClient.get_env_setting")
    def test_ensure_index_exists_times_out_when_not_ready(
        self, mock_get_env_setting: MagicMock, mock_monotonic: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            PINECONE_INDEX_NAME="rag-index",
            PINECONE_CLOUD="aws",
            PINECONE_REGION="us-east-1",
            EMBEDDING_DIMENSION=1024,
            PINECONE_READY_TIMEOUT=5,
        )
        mock_monotonic.side_effect = [0.0, 6.0]
        mock_pc = MagicMock(name="pinecone_client")
        mock_pc.has_index.return_value = False
        mock_pc.describe_index.return_value = {"status": {"ready": False}}

        with self.assertRaises(TimeoutError):
            ensure_index_exists(pc=mock_pc)

    @patch("enterprise_rag.infra.pineconeClient.PineconeVectorStore")
    @patch("enterprise_rag.infra.pineconeClient.get_env_setting")
    def test_get_vector_store_builds_langchain_store(
        self, mock_get_env_setting: MagicMock, mock_store_cls: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            PINECONE_INDEX_NAME="rag-index"
        )
        mock_pc = MagicMock(name="pinecone_client")
        mock_pc.has_index.return_value = True
        mock_index = MagicMock(name="pinecone_index")
        mock_pc.Index.return_value = mock_index
        mock_embedding = MagicMock(name="embeddings")
        mock_store = MagicMock(name="vector_store")
        mock_store_cls.return_value = mock_store

        result = get_vector_store(
            embedding=mock_embedding,
            namespace="tenant-a",
            pc=mock_pc,
        )

        self.assertIs(result, mock_store)
        mock_pc.Index.assert_called_once_with("rag-index")
        mock_store_cls.assert_called_once_with(
            index=mock_index,
            embedding=mock_embedding,
            namespace="tenant-a",
        )

    @patch("enterprise_rag.infra.pineconeClient.get_env_setting")
    def test_get_pinecone_index_raises_without_index_name(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(PINECONE_INDEX_NAME="")
        with self.assertRaises(ValueError):
            get_pinecone_index(pc=MagicMock())


if __name__ == "__main__":
    unittest.main()
