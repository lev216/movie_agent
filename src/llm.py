"""Модель из OpenRouter для LangChain."""

import json

import httpx
from langchain_openrouter import ChatOpenRouter
from openrouter import OpenRouter
from openrouter.errors import OpenRouterError, TooManyRequestsResponseError
from openrouter.utils import BackoffStrategy, RetryConfig
from pydantic import SecretStr

MAX_TOKENS = 8000
TIMEOUT_MS = 120_000
RETRIES = RetryConfig(
    "backoff", BackoffStrategy(500, 4000, 1.5, 15_000), retry_connection_errors=True
)

LLM_ERRORS = (OpenRouterError, httpx.HTTPError)

LIMIT_RETRIES = 2
LIMIT_RETRY_DELAY = 2.0


def error_reason(error: OpenRouterError) -> str:
    """Причина ошибки. На сбой провайдера OpenRouter пишет общее «Provider returned error»,
    а подробности кладёт в error.metadata.raw."""
    try:
        raw = json.loads(error.body)["error"]["metadata"]["raw"]
    except (ValueError, KeyError, TypeError):
        raw = None
    return raw[:300] if isinstance(raw, str) and raw else str(error)


def _is_daily_limit(error: OpenRouterError) -> bool:
    return "per-day" in error_reason(error)


def is_temporary_limit(error: Exception) -> bool:
    """429 из-за перегрузки модели, который стоит повторить."""
    return isinstance(error, TooManyRequestsResponseError) and not _is_daily_limit(error)


def create_model(api_key: str, model: str) -> ChatOpenRouter:
    client = OpenRouter(api_key=api_key, timeout_ms=TIMEOUT_MS, retry_config=RETRIES)
    return ChatOpenRouter(
        model=model, api_key=SecretStr(api_key), client=client, max_tokens=MAX_TOKENS
    )


def describe_error(error: Exception) -> str:
    if not isinstance(error, OpenRouterError):
        return "Нет связи с OpenRouter, проверьте подключение к Интернету."
    if error.status_code == 401:
        return "OpenRouter отклонил ключ: проверьте OPENROUTER_API_KEY."
    if error.status_code == 402:
        return "На счёте OpenRouter не хватает средств: https://openrouter.ai/credits"
    reason = error_reason(error)
    if error.status_code == 429 and _is_daily_limit(error):
        return f"Дневной лимит бесплатных запросов OpenRouter исчерпан. {reason}"
    if error.status_code == 429:
        return f"Модель сейчас перегружена, попробуйте через минуту или выберите другую. {reason}"
    if error.status_code == 200 or error.status_code >= 500:
        return "Модель не смогла ответить. Попробуйте ещё раз."
    return f"OpenRouter вернул ошибку {error.status_code}: {reason}"
