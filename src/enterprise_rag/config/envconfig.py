from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    AWS_ACCESS_KEY: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_REGION: str = ""
    EMBEDDING_MODEL: str = ""
    CHAT_MODEL: str = ""
    EMBEDDING_DIMENSION: int = 1024
    S3_BUCKET: str = ""
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = ""
    PINECONE_CLOUD: str = ""
    PINECONE_REGION: str = ""
    PINECONE_READY_TIMEOUT: int = 180
    MONGODB_URI: str = ""
    RIUS_API_KEY: str = ""
    RIUS_SERVICE_NAME: str = ""
    RIUS_DISABLED: bool = False
    RIUS_CAPTURE_CONTENT: bool = False
    DATABASE_URL: str = ""
    DATABASE_URL_POOLED: str = ""
    SQS_URL: str = ""


@lru_cache
def get_env_setting() -> EnvSettings:
    return EnvSettings()
