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
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langfuse import Langfuse, propagate_attributes
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import StateSnapshot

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
с годом, страной, режиссёром и главным актёром и спроси, какой нужен. Если неясно, о каком \
человеке речь, так же перечисли варианты с профессией и известными фильмами.

Подборку показывай нумерованным списком по полю position: название, год, рейтинг и одно \
предложение о сюжете. Если next_offset не пустой, предложи следующие 5. Когда пользователю ничего \
не понравилось, сразу покажи следующую порцию той же подборки. Если порог min_votes низкий \
(меньше 100), предупреди, что оценок пока мало. В подборке похожих фильмов сначала назови фильм, \
для которого она подобрана, а в фильмах актёра указывай его роль.

Пользователь может сослаться на фильм номером или словами («расскажи про второй»): находи его \
в диалоге и используй его tmdb_id.

Ответ выводится в терминал, поэтому пиши обычным текстом без таблиц и markdown-разметки. \
Не упоминай названия инструментов и их параметры."""


class MovieAgent:
    """Агент с памятью диалога в хранилище LangGraph: один диалог - один thread_id."""

    def __init__(
        self,
        model: BaseChatModel,
        context: ToolContext,
        langfuse: Langfuse,
        memory: BaseCheckpointSaver | None = None,
        thread_id: str | None = None,
    ):
        self._context = context
        self._langfuse = langfuse
        middleware: list[AgentMiddleware[Any, Any, Any]] = [
            ModelCallLimitMiddleware(run_limit=MAX_STEPS, exit_behavior="error"),
            ObservabilityMiddleware(langfuse),
            ModelRetryMiddleware(
                max_retries=LIMIT_RETRIES,
                retry_on=is_temporary_limit,
                on_failure="error",
                initial_delay=LIMIT_RETRY_DELAY,
                jitter=False,
            ),
        ]
        self._agent: Any = create_agent(
            model,
            TOOLS,
            system_prompt=SYSTEM_PROMPT.format(today=date.today().isoformat()),
            context_schema=ToolContext,
            middleware=middleware,
            checkpointer=memory or InMemorySaver(),
        )
        self.thread_id = thread_id or str(uuid.uuid4())

    def reset(self) -> None:
        """Начать новый диалог. Прошлый остаётся в хранилище."""
        self.thread_id = str(uuid.uuid4())

    @property
    def messages(self) -> list[AnyMessage]:
        """История диалога до последнего успешного ответа включительно."""
        messages: list[AnyMessage] = self._last_answer().values.get("messages", [])
        return messages

    def ask(self, text: str) -> str:
        log_question(text)
        with (
            propagate_attributes(session_id=self.thread_id, trace_name="movie-agent"),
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
            trace.update(output=answer)
            log_answer(history)
            return answer

    def _run(self, text: str) -> list[AnyMessage]:
        try:
            result = self._agent.invoke(
                {"messages": [HumanMessage(text)]},
                config=self._last_answer().config,
                context=self._context,
            )
        except ModelCallLimitExceededError:
            raise AgentError(
                "Не получилось ответить за разумное число шагов. Переформулируйте запрос."
            ) from None
        messages: list[AnyMessage] = result["messages"]
        return messages

    def _last_answer(self) -> StateSnapshot:
        """Состояние диалога после последнего успешного ответа.

        Если ответ сорвался на полпути, в хранилище остаются его промежуточные шаги:
        вопрос без ответа, вызовы инструментов. Новый вопрос продолжает диалог не с них,
        а с последнего полного ответа, поэтому идём от свежего состояния к предыдущим.
        """
        snapshot = self._agent.get_state({"configurable": {"thread_id": self.thread_id}})
        while snapshot.parent_config is not None and not _answered(snapshot):
            snapshot = self._agent.get_state(snapshot.parent_config)
        return snapshot


def _answered(snapshot: StateSnapshot) -> bool:
    messages = snapshot.values.get("messages")
    if not messages:
        return True
    last = messages[-1]
    return isinstance(last, AIMessage) and not last.tool_calls and bool(last.text.strip())
