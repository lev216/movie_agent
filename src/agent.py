"""Агент на LangChain: модель выбирает инструмент, результат возвращается ей же."""

import uuid
from datetime import date
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage
from langfuse import Langfuse, propagate_attributes

from .errors import AgentError
from .llm import LIMIT_RETRIES, LIMIT_RETRY_DELAY, is_temporary_limit
from .observability import ObservabilityMiddleware, log_answer, log_question
from .tools import TOOLS, ToolContext

MAX_STEPS = 8  # обращений к модели на одно сообщение пользователя

SYSTEM_PROMPT = """\
Ты заядлый киноман и помогаешь пользователю с выбором фильма. Сегодня {today}. \
Отвечай на языке пользователя.

Факты о фильмах (рейтинги, актёры, даты, награды, длительность) бери только из результатов \
инструментов. Если поле пустое, скажи, что данных нет, или не упоминай его, но не дополняй \
по памяти. На вопросы о фильмах, которые уже есть в диалоге, отвечай по прошлым результатам, \
если в них хватает данных.

Карточка фильма: название и год, краткое описание, рейтинг TMDB с числом голосов и оценки \
других сайтов, если они есть, режиссёр, актёры (все, что вернул инструмент), длительность и награды.

Если несколько фильмов подходит под описание, не выбирай сам: коротко перечисли варианты \
с годом, страной, режиссёром и главным актёром и спроси, какой нужен.

Подборку показывай нумерованным списком по полю position: название, год, рейтинг и одно \
предложение о сюжете. Если next_offset не пустой, предложи следующие 5. Когда пользователю ничего \
не понравилось, сразу покажи следующую порцию той же подборки. Если порог min_votes низкий \
(меньше 100), предупреди, что оценок пока мало.

Пользователь может сослаться на фильм номером или словами («расскажи про второй»): находи его \
в диалоге и используй его tmdb_id.

Ответ выводится в терминал, поэтому пиши обычным текстом без таблиц и markdown-разметки. \
Не упоминай названия инструментов и их параметры."""


class MovieAgent:
    def __init__(self, model: BaseChatModel, context: ToolContext, langfuse: Langfuse):
        self._model = model
        self._context = context
        self._langfuse = langfuse
        self.reset()

    def reset(self) -> None:
        """Начать новый диалог с чистой памятью."""
        self.session_id = str(uuid.uuid4())
        self.messages: list[AnyMessage] = []
        middleware: list[AgentMiddleware[Any, Any, Any]] = [
            ModelCallLimitMiddleware(run_limit=MAX_STEPS, exit_behavior="error"),
            ObservabilityMiddleware(self._langfuse),
            ModelRetryMiddleware(
                max_retries=LIMIT_RETRIES,
                retry_on=is_temporary_limit,
                on_failure="error",
                initial_delay=LIMIT_RETRY_DELAY,
                jitter=False,
            ),
        ]
        self._agent: Any = create_agent(
            self._model,
            TOOLS,
            system_prompt=SYSTEM_PROMPT.format(today=date.today().isoformat()),
            context_schema=ToolContext,
            middleware=middleware,
        )

    def ask(self, text: str) -> str:
        log_question(text)
        with (
            propagate_attributes(session_id=self.session_id, trace_name="movie-agent"),
            self._langfuse.start_as_current_observation(
                name="movie-agent", as_type="agent", input=text
            ) as trace,
        ):
            try:
                history = self._run(text)
                answer = history[-1].text.strip()
                if not answer:
                    raise AgentError("Модель вернула пустой ответ. Попробуйте ещё раз.")
            except BaseException as error:
                trace.update(level="ERROR", status_message=str(error) or type(error).__name__)
                raise
            self.messages = history
            trace.update(output=answer)
            log_answer(history)
            return answer

    def _run(self, text: str) -> list[AnyMessage]:
        try:
            result = self._agent.invoke(
                {"messages": [*self.messages, HumanMessage(text)]}, context=self._context
            )
        except ModelCallLimitExceededError:
            raise AgentError(
                "Не получилось ответить за разумное число шагов. Переформулируйте запрос."
            ) from None
        return result["messages"]
