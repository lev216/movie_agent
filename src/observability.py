"""Логирование и трейсинг в Langfuse."""

import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolMessage,
    convert_to_openai_messages,
)
from langfuse import Langfuse

from .config import Settings
from .errors import AgentError, ToolInputError
from .tmdb import TMDBError

log = logging.getLogger(__name__)


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    to_file = logging.FileHandler(log_file, encoding="utf-8")
    to_file.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s"))
    to_console = logging.StreamHandler(sys.stderr)
    to_console.setFormatter(logging.Formatter("  [%(levelname)s] %(message)s"))

    logging.basicConfig(level=logging.WARNING, handlers=[to_file, to_console])
    logging.getLogger(__package__).setLevel(logging.INFO)


def create_langfuse(settings: Settings) -> Langfuse:
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        log.warning("Ключи Langfuse не заданы, трейсинг выключен")
        logging.getLogger("langfuse").setLevel(logging.ERROR)
        return Langfuse(tracing_enabled=False)

    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )
    try:
        ok = client.auth_check()
    except Exception as error:
        log.warning("Langfuse недоступен (%s), трейсы могут не сохраниться", type(error).__name__)
    else:
        if ok:
            log.info("Трейсинг Langfuse включён: %s", settings.langfuse_base_url)
        else:
            log.warning("Langfuse отклонил ключи, трейсы не сохранятся")
    return client


def log_question(text: str) -> None:
    log.info("Запрос пользователя: %s", text)


def log_answer(history: Sequence[AnyMessage]) -> None:
    used = [m.name or "?" for m in _current_turn(history) if isinstance(m, ToolMessage)]
    log.info("Ответ готов, инструменты: %s", ", ".join(used) or "не понадобились")


class ObservabilityMiddleware(AgentMiddleware):
    """Записывает в лог и Langfuse каждый шаг модели и каждый вызов инструмента."""

    def __init__(self, langfuse: Langfuse):
        super().__init__()
        self._langfuse = langfuse

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        turn = _current_turn(request.messages)
        step = 1 + sum(isinstance(m, AIMessage) for m in turn)
        system = [request.system_message] if request.system_message else []
        with self._langfuse.start_as_current_observation(
            name=f"llm-step-{step}",
            as_type="generation",
            model=getattr(request.model, "model_name", None),
            input=convert_to_openai_messages([*system, *request.messages]),
        ) as generation:
            try:
                response = handler(request)
            except ValueError as error:
                log.error("OpenRouter вернул ответ без результата: %s", error)
                raise AgentError("Модель не смогла ответить. Попробуйте ещё раз.") from None

            message = response.result[-1]
            assert isinstance(message, AIMessage)
            info = message.response_metadata
            generation.update(
                model=info.get("model_name"),
                output=convert_to_openai_messages(message),
                metadata={"finish_reason": info.get("finish_reason")},
                **_usage(message),
            )
            _check_finished(message)
            return response

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Any]
    ) -> Any:
        call = request.tool_call
        name, arguments = call["name"], call["args"]
        log.info("Агент выбрал инструмент: %s %s", name, json.dumps(arguments, ensure_ascii=False))
        started = time.perf_counter()
        with self._langfuse.start_as_current_observation(
            name=name, as_type="tool", input=arguments
        ) as span:
            try:
                result = handler(request)
            except (ToolInputError, TMDBError) as error:
                result = _failed(call, str(error))
            except Exception:
                log.exception("Инструмент %s упал", name)
                result = _failed(call, "Внутренняя ошибка инструмента")

            if result.status == "error":
                log.warning("Инструмент %s вернул ошибку: %s", name, result.text)
                span.update(output=result.text, level="ERROR", status_message=result.text)
            else:
                output = json.loads(result.text)
                span.update(output=output)
                elapsed = (time.perf_counter() - started) * 1000
                log.info("Инструмент %s: %s, %.0f мс", name, _summary(output), elapsed)
            return result


def _current_turn(messages: Sequence[AnyMessage]) -> Sequence[AnyMessage]:
    """Сообщения после последнего вопроса пользователя."""
    last = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    return messages[last + 1 :]


def _failed(call: Any, message: str) -> ToolMessage:
    return ToolMessage(message, name=call["name"], tool_call_id=call["id"], status="error")


def _usage(message: AIMessage) -> dict[str, Any]:
    usage = message.usage_metadata
    if not usage:
        return {}
    cached = usage.get("input_token_details", {}).get("cache_read") or 0
    cost = message.response_metadata.get("cost")
    return {
        "usage_details": {
            "input": usage["input_tokens"] - cached,
            "input_cached_tokens": cached,
            "output": usage["output_tokens"],
        },
        "cost_details": {"total": cost} if cost is not None else None,
    }


def _check_finished(message: AIMessage) -> None:
    reason = message.response_metadata.get("finish_reason")
    if reason == "length":
        raise AgentError("Ответ получился слишком длинным. Попробуйте сузить запрос.")
    if reason == "content_filter":
        raise AgentError("Модель отказалась отвечать на этот запрос.")
    if reason == "error" or message.invalid_tool_calls:
        raise AgentError("Модель не смогла ответить. Попробуйте ещё раз.")


def _summary(output: dict) -> str:
    if "movies" in output:
        return f"фильмов {len(output['movies'])} из {output['total']}"
    if output["status"] == "ambiguous":
        return f"нужно уточнение, вариантов {len(output['options'])}"
    if output["status"] == "found":
        return f"найден «{output['movie']['title']}» (id {output['movie']['tmdb_id']})"
    return "ничего не найдено"
