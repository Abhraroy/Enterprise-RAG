from enterprise_rag.config.envconfig import get_env_setting
from pydantic import ValidationError


def test_env_settings():
    try:
        config = get_env_setting()
        print("All environment variables loaded successfully")
        get_env_setting.cache_clear()
        print(
            "Pinecone Config:", config.PINECONE_INDEX_NAME, "-", config.PINECONE_CLOUD
        )
    except ValidationError as e:
        print(f"Environment validation failed: {e}")


if __name__ == "__main__":
    test_env_settings()
