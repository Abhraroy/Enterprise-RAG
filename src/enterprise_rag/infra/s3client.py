import boto3
from functools import lru_cache

from enterprise_rag.config.envconfig import get_env_setting


@lru_cache(maxsize=1)
def get_s3_client():
    settings = get_env_setting()
    client_kwargs: dict[str, str] = {"region_name": settings.AWS_REGION}
    if settings.AWS_ACCESS_KEY and settings.AWS_SECRET_ACCESS_KEY:
        client_kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY
        client_kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY

    return boto3.client("s3", **client_kwargs)
