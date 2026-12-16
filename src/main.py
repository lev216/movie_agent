"""Диалог с агентом в терминале: python -m src.main"""

import logging
import sys

from .agent import MovieAgent
from .config import ConfigError, load_settings
from .errors import AgentError
from .llm import LLM_ERRORS, create_model, describe_error
from .observability import create_langfuse, setup_logging
from .omdb import OMDbClient
from .tmdb import TMDBClient
from .tools import ToolContext

log = logging.getLogger(f"{__package__}.cli")

GREETING = """\
Я помогу с фильмами: расскажу о конкретном, подберу по жанру или теме, покажу лучшие за период.
/new - новый диалог, /exit - выход."""


def chat(agent: MovieAgent) -> None:
    print(GREETING)
    while True:
        try:
            text = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text == "/exit":
            return
        if text == "/new":
            agent.reset()
            print("Начали новый диалог.")
            continue
        try:
            print(f"\nАгент: {agent.ask(text)}")
        except AgentError as error:
            log.warning("%s", error)
            print(f"\nАгент: {error}")
        except LLM_ERRORS as error:
            log.error("Сбой OpenRouter: %s", type(error).__name__)
            print(f"\n{describe_error(error)}")
        except KeyboardInterrupt:
            print("\nЗапрос прерван.")


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    setup_logging(settings.log_file)
    log.info("Модель: %s", settings.model)
    langfuse = create_langfuse(settings)
    model = create_model(settings.openrouter_api_key, settings.model)
    tmdb = TMDBClient(settings.tmdb_api_key)
    omdb = OMDbClient(settings.omdb_api_key)
    if not settings.omdb_api_key:
        log.info("OMDB_API_KEY не задан, карточки будут без наград")
    try:
        chat(MovieAgent(model, ToolContext(tmdb, omdb), langfuse))
    finally:
        langfuse.flush()
        tmdb.close()
        omdb.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
