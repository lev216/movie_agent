"""Модель из OpenRouter для LangChain."""

import httpx
from langchain_openrouter import ChatOpenRouter
from openrouter import OpenRouter
from openrouter.errors import OpenRouterError
from openrouter.utils import BackoffStrategy, RetryConfig
from pydantic import SecretStr

MAX_TOKENS = 8000
TIMEOUT_MS = 120_000
RETRIES = RetryConfig(
    "backoff", BackoffStrategy(500, 4000, 1.5, 15_000), retry_connection_errors=True
)

LLM_ERRORS = (OpenRouterError, httpx.HTTPError)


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
    if error.status_code == 429:
        return "Превышен лимит запросов к модели, попробуйте чуть позже."
    if error.status_code == 200 or error.status_code >= 500:
        return "Модель не смогла ответить. Попробуйте ещё раз."
    return f"OpenRouter вернул ошибку {error.status_code}: {error}"
