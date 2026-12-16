"""Настройки из переменных окружения и файла .env."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(Exception):
    """Не хватает обязательного конфига."""


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    model: str
    tmdb_api_key: str
    omdb_api_key: str | None
    log_file: Path
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str
    database_url: str | None


def _required(name: str, hint: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"Не задан {name} в .env ({hint}).")
    return value


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        openrouter_api_key=_required("OPENROUTER_API_KEY", "ключ для использования OpenRouter API"),
        model=_required(
            "MOVIE_AGENT_MODEL",
            "модель OpenRouter с поддержкой tools",
        ),
        tmdb_api_key=_required("TMDB_API_KEY", "ключ для использования TMDB API"),
        omdb_api_key=os.environ.get("OMDB_API_KEY") or None,
        log_file=PROJECT_ROOT / (os.environ.get("MOVIE_AGENT_LOG_FILE") or "logs/agent.log"),
        langfuse_public_key=os.environ.get("LANGFUSE_PUBLIC_KEY") or None,
        langfuse_secret_key=os.environ.get("LANGFUSE_SECRET_KEY") or None,
        langfuse_base_url=os.environ.get("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com",
        database_url=os.environ.get("DATABASE_URL") or None,
    )
