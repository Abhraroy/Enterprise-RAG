import unittest
from unittest.mock import MagicMock, patch

from enterprise_rag.config.envconfig import EnvSettings
from enterprise_rag.infra.bedrock import (
    get_bedrock_chat_model,
    get_bedrock_embeddings,
    get_bedrock_runtime_client,
)


class TestBedrockClients(unittest.TestCase):
    def setUp(self) -> None:
        get_bedrock_runtime_client.cache_clear()

    def tearDown(self) -> None:
        get_bedrock_runtime_client.cache_clear()

    @patch("enterprise_rag.infra.bedrock.boto3.client")
    @patch("enterprise_rag.infra.bedrock.get_env_setting")
    def test_get_bedrock_runtime_client_caches_and_passes_credentials(
        self, mock_get_env_setting: MagicMock, mock_boto_client: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            AWS_REGION="us-east-1",
            AWS_ACCESS_KEY="ak",
            AWS_SECRET_ACCESS_KEY="sk",
        )
        sentinel = MagicMock(name="bedrock_runtime")
        mock_boto_client.return_value = sentinel

        first = get_bedrock_runtime_client()
        second = get_bedrock_runtime_client()

        self.assertIs(first, sentinel)
        self.assertIs(first, second)
        mock_boto_client.assert_called_once_with(
            "bedrock-runtime",
            region_name="us-east-1",
            aws_access_key_id="ak",
            aws_secret_access_key="sk",
        )

    @patch("enterprise_rag.infra.bedrock.BedrockEmbeddings")
    @patch("enterprise_rag.infra.bedrock.get_env_setting")
    def test_get_bedrock_embeddings_uses_env_settings(
        self, mock_get_env_setting: MagicMock, mock_embeddings_cls: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            AWS_REGION="us-east-1",
            EMBEDDING_MODEL="amazon.titan-embed-text-v2:0",
            EMBEDDING_DIMENSION=1024,
        )
        mock_runtime = MagicMock(name="bedrock_runtime")
        sentinel = MagicMock(name="embeddings")
        mock_embeddings_cls.return_value = sentinel

        result = get_bedrock_embeddings(client=mock_runtime)

        self.assertIs(result, sentinel)
        mock_embeddings_cls.assert_called_once_with(
            client=mock_runtime,
            model_id="amazon.titan-embed-text-v2:0",
            normalize=True,
            region_name="us-east-1",
            dimensions=1024,
        )

    @patch("enterprise_rag.infra.bedrock.get_env_setting")
    def test_get_bedrock_embeddings_raises_without_model_id(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(EMBEDDING_MODEL="")
        with self.assertRaises(ValueError):
            get_bedrock_embeddings(client=MagicMock())

    @patch("enterprise_rag.infra.bedrock.ChatBedrockConverse")
    @patch("enterprise_rag.infra.bedrock.get_env_setting")
    def test_get_bedrock_chat_model_uses_env_settings(
        self, mock_get_env_setting: MagicMock, mock_chat_cls: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            AWS_REGION="us-east-1",
            CHAT_MODEL="anthropic.claude-3-5-sonnet-20241022-v2:0",
        )
        mock_runtime = MagicMock(name="bedrock_runtime")
        sentinel = MagicMock(name="chat_model")
        mock_chat_cls.return_value = sentinel

        result = get_bedrock_chat_model(
            temperature=0.2,
            max_tokens=1024,
            streaming=True,
            client=mock_runtime,
        )

        self.assertIs(result, sentinel)
        mock_chat_cls.assert_called_once_with(
            client=mock_runtime,
            model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
            temperature=0.2,
            streaming=True,
            region_name="us-east-1",
            max_tokens=1024,
        )

    @patch("enterprise_rag.infra.bedrock.get_env_setting")
    def test_get_bedrock_chat_model_raises_without_model_id(
        self, mock_get_env_setting: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(CHAT_MODEL="")
        with self.assertRaises(ValueError):
            get_bedrock_chat_model(client=MagicMock())


if __name__ == "__main__":
    unittest.main()
