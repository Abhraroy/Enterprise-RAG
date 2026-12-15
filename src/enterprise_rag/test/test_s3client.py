import unittest
from unittest.mock import MagicMock, patch

from enterprise_rag.config.envconfig import EnvSettings
from enterprise_rag.infra.s3client import get_s3_client


class TestGetS3Client(unittest.TestCase):
    def setUp(self) -> None:
        get_s3_client.cache_clear()

    def tearDown(self) -> None:
        get_s3_client.cache_clear()

    @patch("enterprise_rag.infra.s3client.boto3.client")
    @patch("enterprise_rag.infra.s3client.get_env_setting")
    def test_creates_s3_client_with_configured_region(
        self, mock_get_env_setting: MagicMock, mock_boto3_client: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            _env_file=None, AWS_REGION="us-east-1"
        )
        expected_client = MagicMock(name="s3_client")
        mock_boto3_client.return_value = expected_client

        client = get_s3_client()

        self.assertIs(client, expected_client)
        mock_get_env_setting.assert_called_once_with()
        mock_boto3_client.assert_called_once_with("s3", region_name="us-east-1")

    @patch("enterprise_rag.infra.s3client.boto3.client")
    @patch("enterprise_rag.infra.s3client.get_env_setting")
    def test_passes_explicit_aws_credentials_when_configured(
        self, mock_get_env_setting: MagicMock, mock_boto3_client: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            _env_file=None,
            AWS_REGION="us-east-1",
            AWS_ACCESS_KEY="test-key",
            AWS_SECRET_ACCESS_KEY="test-secret",
        )
        expected_client = MagicMock(name="s3_client")
        mock_boto3_client.return_value = expected_client

        client = get_s3_client()

        self.assertIs(client, expected_client)
        mock_boto3_client.assert_called_once_with(
            "s3",
            region_name="us-east-1",
            aws_access_key_id="test-key",
            aws_secret_access_key="test-secret",
        )

    @patch("enterprise_rag.infra.s3client.boto3.client")
    @patch("enterprise_rag.infra.s3client.get_env_setting")
    def test_caches_s3_client_instance(
        self, mock_get_env_setting: MagicMock, mock_boto3_client: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            _env_file=None, AWS_REGION="ap-south-1"
        )
        mock_boto3_client.side_effect = [
            MagicMock(name="first"),
            MagicMock(name="second"),
        ]

        first_client = get_s3_client()
        second_client = get_s3_client()

        self.assertIs(first_client, second_client)
        mock_get_env_setting.assert_called_once_with()
        mock_boto3_client.assert_called_once_with("s3", region_name="ap-south-1")

    @patch("enterprise_rag.infra.s3client.boto3.client")
    @patch("enterprise_rag.infra.s3client.get_env_setting")
    def test_cache_clear_recreates_client(
        self, mock_get_env_setting: MagicMock, mock_boto3_client: MagicMock
    ) -> None:
        mock_get_env_setting.side_effect = [
            EnvSettings(_env_file=None, AWS_REGION="us-east-1"),
            EnvSettings(_env_file=None, AWS_REGION="eu-west-1"),
        ]
        first_mock = MagicMock(name="first")
        second_mock = MagicMock(name="second")
        mock_boto3_client.side_effect = [first_mock, second_mock]

        first_client = get_s3_client()
        get_s3_client.cache_clear()
        second_client = get_s3_client()

        self.assertIs(first_client, first_mock)
        self.assertIs(second_client, second_mock)
        self.assertEqual(mock_boto3_client.call_count, 2)
        mock_boto3_client.assert_any_call("s3", region_name="us-east-1")
        mock_boto3_client.assert_any_call("s3", region_name="eu-west-1")

    @patch("enterprise_rag.infra.s3client.boto3.client")
    @patch("enterprise_rag.infra.s3client.get_env_setting")
    def test_propagates_boto3_error_without_caching(
        self, mock_get_env_setting: MagicMock, mock_boto3_client: MagicMock
    ) -> None:
        mock_get_env_setting.return_value = EnvSettings(
            _env_file=None, AWS_REGION="us-west-2"
        )
        recovered_client = MagicMock(name="recovered")
        mock_boto3_client.side_effect = [RuntimeError("boom"), recovered_client]

        with self.assertRaisesRegex(RuntimeError, "boom"):
            get_s3_client()

        client = get_s3_client()
        self.assertIs(client, recovered_client)
        self.assertEqual(mock_boto3_client.call_count, 2)


if __name__ == "__main__":
    unittest.main()
