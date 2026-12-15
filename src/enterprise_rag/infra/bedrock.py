from functools import lru_cache
from typing import Any

import boto3
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse

from enterprise_rag.config.envconfig import get_env_setting


@lru_cache(maxsize=1)
def get_bedrock_runtime_client():
    """Return a cached boto3 Bedrock Runtime client configured from environment settings."""
    settings = get_env_setting()
    client_kwargs: dict[str, str] = {"region_name": settings.AWS_REGION}
    if settings.AWS_ACCESS_KEY and settings.AWS_SECRET_ACCESS_KEY:
        client_kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY
        client_kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY

    return boto3.client("bedrock-runtime", **client_kwargs)


def get_bedrock_embeddings(
    model_id: str | None = None,
    dimensions: int | None = None,
    normalize: bool = True,
    client: Any = None,
) -> BedrockEmbeddings:
    """Create a LangChain BedrockEmbeddings client using env configuration."""
    settings = get_env_setting()
    target_model_id = model_id or settings.EMBEDDING_MODEL
    if not target_model_id:
        raise ValueError(
            "Bedrock embedding model is not configured. Set EMBEDDING_MODEL in .env or pass model_id."
        )

    bedrock_client = client if client is not None else get_bedrock_runtime_client()
    target_dimensions = (
        dimensions if dimensions is not None else settings.EMBEDDING_DIMENSION
    )

    embed_kwargs: dict[str, Any] = {
        "client": bedrock_client,
        "model_id": target_model_id,
        "normalize": normalize,
    }
    if settings.AWS_REGION:
        embed_kwargs["region_name"] = settings.AWS_REGION
    if target_dimensions and target_dimensions > 0:
        embed_kwargs["dimensions"] = target_dimensions

    return BedrockEmbeddings(**embed_kwargs)


def get_bedrock_chat_model(
    model_id: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    streaming: bool = False,
    client: Any = None,
    **kwargs: Any,
) -> ChatBedrockConverse:
    """Create a LangChain ChatBedrockConverse client using env configuration."""
    settings = get_env_setting()
    target_model_id = model_id or settings.CHAT_MODEL
    if not target_model_id:
        raise ValueError(
            "Bedrock chat model is not configured. Set CHAT_MODEL in .env or pass model_id."
        )

    bedrock_client = client if client is not None else get_bedrock_runtime_client()

    chat_kwargs: dict[str, Any] = {
        "client": bedrock_client,
        "model_id": target_model_id,
        "temperature": temperature,
        "streaming": streaming,
        **kwargs,
    }
    if settings.AWS_REGION:
        chat_kwargs["region_name"] = settings.AWS_REGION
    if max_tokens is not None:
        chat_kwargs["max_tokens"] = max_tokens

    return ChatBedrockConverse(**chat_kwargs)
