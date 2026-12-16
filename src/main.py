"""Диалог с агентом в терминале: python -m src.main"""

import contextlib
import logging
import sys

from langchain_core.messages import HumanMessage
from openrouter.errors import OpenRouterError

from .agent import MovieAgent
from .config import ConfigError, load_settings
from .errors import AgentError
from .llm import LLM_ERRORS, create_model, describe_error, error_reason
from .memory import MEMORY_ERRORS, last_thread, open_memory
from .observability import create_langfuse, setup_logging
from .omdb import OMDbClient
from .tmdb import TMDBClient
from .tools import ToolContext

with contextlib.suppress(ImportError):
    import readline  # noqa: F401

log = logging.getLogger(f"{__package__}.cli")

GREETING = """\
Я помогу с фильмами: расскажу о конкретном, подберу по жанру или теме, покажу лучшие за период.
/new - новый диалог, /exit - выход."""


def clean_input(text: str) -> str:
    """Убирает обрывки символов, которые терминал оставляет после стирания кириллицы."""
    raw = text.encode("utf-8", "surrogateescape")
    return raw.decode("utf-8", "ignore").strip()


def resume_note(agent: MovieAgent) -> str | None:
    questions = [m.text for m in agent.messages if isinstance(m, HumanMessage)]
    if not questions:
        return None
    last = questions[-1] if len(questions[-1]) <= 80 else questions[-1][:79] + "…"
    return (
        f"Продолжаем прошлый диалог: вопросов {len(questions)}, последний - «{last}». "
        "/new - начать новый."
    )


def chat(agent: MovieAgent) -> None:
    print(GREETING)
    note = resume_note(agent)
    if note:
        print(note)
    while True:
        try:
            text = clean_input(input("\nВы: "))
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
            reason = error_reason(error) if isinstance(error, OpenRouterError) else error
            log.error("Сбой OpenRouter: %s: %s", type(error).__name__, reason)
            print(f"\n{describe_error(error)}")
        except MEMORY_ERRORS as error:
            log.error("Сбой базы памяти: %s: %s", type(error).__name__, error)
            print("\nНет связи с базой, где хранится диалог. Проверьте, что Postgres запущен.")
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
        with open_memory(settings.database_url) as memory:
            agent = MovieAgent(
                model, ToolContext(tmdb, omdb), langfuse, memory, thread_id=last_thread(memory)
            )
            chat(agent)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        langfuse.flush()
        tmdb.close()
        omdb.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
