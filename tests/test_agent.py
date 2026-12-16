import json
import logging
import os
import uuid

import httpx
import psycopg
import pytest
from fakes import FakeOpenRouter, call, calls, movie, text
from langfuse import Langfuse
from openrouter.errors import OpenRouterError
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from psycopg import sql
from psycopg.conninfo import make_conninfo
from test_tools import make_context

from src.agent import MAX_STEPS, MovieAgent
from src.errors import AgentError
from src.llm import create_model, describe_error
from src.main import clean_input, resume_note
from src.memory import last_thread, open_memory
from src.observability import setup_logging

EXPORTER = InMemorySpanExporter()
LANGFUSE = Langfuse(
    public_key="pk-test",
    secret_key="sk-test",
    base_url="http://localhost:1",
    span_exporter=EXPORTER,
)
TOP_1994 = call("top_movies_by_period", {"year": 1994})
DAILY_LIMIT = "Rate limit exceeded: free-models-per-day."
UPSTREAM_LIMIT = "z-ai/glm-5.3:free is temporarily rate-limited upstream."


def limited(raw):
    """429 в том виде, в каком его присылает OpenRouter при сбое провайдера."""
    error = {"code": 429, "message": "Provider returned error", "metadata": {"raw": raw}}
    return httpx.Response(429, json={"error": error})


def make_agent(*replies, movies=()):
    server = FakeOpenRouter(*replies)
    context, _ = make_context(list(movies))
    return MovieAgent(server.model, context, LANGFUSE), server


def restart(server, memory):
    """Новый запуск программы: новый агент на том же хранилище продолжает последний диалог."""
    context, _ = make_context([])
    return MovieAgent(server.model, context, LANGFUSE, memory, thread_id=last_thread(memory))


def roles_and_texts(request):
    return [(m["role"], m.get("content")) for m in request["messages"][1:]]


@pytest.fixture(params=["memory", "postgres"])
def memory(request):
    if request.param == "memory":
        with open_memory(None) as saver:
            yield saver
        return
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL не задан")
    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with open_memory(make_conninfo(url, options=f"-c search_path={schema}")) as saver:
                yield saver
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_tool_result_goes_back_to_model():
    agent, server = make_agent(
        calls(call("find_movie", {"title": "Дюна"})),
        text("Вот «Дюна»"),
        movies=[movie(1, "Дюна", 2021)],
    )
    assert agent.ask("Расскажи про Дюну") == "Вот «Дюна»"
    result = server.requests[1]["messages"][-1]
    assert result["role"] == "tool"
    assert result["tool_call_id"] == "call_1"
    assert json.loads(result["content"])["movie"]["title"] == "Дюна"


def test_request_uses_configured_model_and_tools():
    agent, server = make_agent(text("привет"))
    agent.ask("привет")
    request = server.requests[0]
    assert request["model"] == "vendor/model"
    assert [t["function"]["name"] for t in request["tools"]] == [
        "find_movie",
        "search_by_theme",
        "top_movies_by_period",
        "similar_movies",
        "director_movies",
        "actor_movies",
    ]


def test_dialog_memory_and_reset():
    agent, server = make_agent(text("один"), text("два"), text("три"))
    agent.ask("первый")
    agent.ask("второй")
    messages = server.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "первый"
    session = agent.thread_id
    agent.reset()
    agent.ask("третий")
    assert len(server.requests[2]["messages"]) == 2
    assert agent.thread_id != session


def test_reasoning_is_returned_unchanged():
    reasoning = [{"type": "reasoning.encrypted", "data": "abc", "index": 0}]
    agent, server = make_agent(calls(TOP_1994, reasoning_details=reasoning), text("ok"))
    agent.ask("лучшие за 1994")
    assert server.requests[1]["messages"][-2]["reasoning_details"] == reasoning


def test_every_parallel_call_gets_result():
    agent, server = make_agent(
        calls(
            call("top_movies_by_period", {"year": 1994}, "a"),
            call("top_movies_by_period", {"year": 1995}, "b"),
        ),
        text("готово"),
    )
    agent.ask("сравни")
    assert [m["tool_call_id"] for m in server.requests[1]["messages"][-2:]] == ["a", "b"]


@pytest.mark.parametrize(
    "name, arguments, hint",
    [
        ("search_by_theme", {}, "жанр"),
        ("search_by_theme", {"genres": ["балет"]}, "genres"),
        ("top_movies_by_period", {"year": "давно"}, "year"),
        ("find_movie", {}, "title"),
        ("find_movie", {"title": "Дюна", "tmdb_id": 404}, "TMDB"),
        ("нет_такого", {}, "not a valid tool"),
    ],
)
def test_tool_error_is_reported_to_model(name, arguments, hint, caplog):
    agent, server = make_agent(calls(call(name, arguments)), text("уточните"))
    assert agent.ask("что-нибудь") == "уточните"
    assert hint in server.requests[1]["messages"][-1]["content"]
    assert f"Инструмент {name} вернул ошибку" in caplog.text


def test_null_arguments_are_treated_as_missing():
    arguments = {"title": "Дюна", "year": None, "actor": None}
    agent, server = make_agent(
        calls(call("find_movie", arguments)), text("ok"), movies=[movie(1, "Дюна", 2021)]
    )
    agent.ask("Дюна")
    assert json.loads(server.requests[1]["messages"][-1]["content"])["status"] == "found"


def test_crash_inside_tool_does_not_break_dialog(monkeypatch):
    agent, server = make_agent(calls(TOP_1994), text("не вышло"))
    monkeypatch.setattr("src.tools._best", lambda *args: 1 / 0)
    assert agent.ask("лучшие за 1994") == "не вышло"
    assert server.requests[1]["messages"][-1]["content"] == "Внутренняя ошибка инструмента"


def test_failed_turn_leaves_memory_usable():
    agent, _ = make_agent(
        text("привет"), calls(TOP_1994), httpx.Response(500, json={}), text("снова работаю")
    )
    agent.ask("привет")
    before = list(agent.messages)
    with pytest.raises(OpenRouterError):
        agent.ask("лучшие за 1994")
    assert agent.messages == before
    assert agent.ask("ещё раз") == "снова работаю"


@pytest.mark.parametrize(
    "reply",
    [
        calls(call("find_movie", '{"title": "Дю')),
        {"content": "обрыв", "finish_reason": "length"},
        {"content": "", "finish_reason": "error"},
        {"content": "", "finish_reason": "content_filter"},
        {"content": ""},
    ],
)
def test_unusable_answers_are_reported(reply):
    agent, _ = make_agent(reply)
    with pytest.raises(AgentError):
        agent.ask("привет")
    assert agent.messages == []


@pytest.mark.parametrize(
    "response, expected",
    [
        (
            httpx.Response(401, json={"error": {"code": 401, "message": "bad"}}),
            "OPENROUTER_API_KEY",
        ),
        (httpx.Response(402, json={"error": {"code": 402, "message": "pay"}}), "средств"),
        (
            httpx.Response(429, json={"error": {"code": 429, "message": DAILY_LIMIT}}),
            "Дневной лимит",
        ),
        (httpx.Response(200, json={"error": {"code": 502, "message": "down"}}), "не смогла"),
    ],
)
def test_api_errors_are_explained(response, expected):
    agent, _ = make_agent(response)
    with pytest.raises(OpenRouterError) as error:
        agent.ask("привет")
    assert expected in describe_error(error.value)


def test_overloaded_model_is_retried(monkeypatch):
    pauses = []
    monkeypatch.setattr("time.sleep", pauses.append)
    agent, server = make_agent(limited(UPSTREAM_LIMIT), limited(UPSTREAM_LIMIT), text("ok"))
    assert agent.ask("привет") == "ok"
    assert len(server.requests) == 3
    assert pauses == [2.0, 4.0]


def test_overloaded_model_error_shows_reason(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    agent, server = make_agent(*[limited(UPSTREAM_LIMIT)] * 3)
    with pytest.raises(OpenRouterError) as error:
        agent.ask("привет")
    assert len(server.requests) == 3
    assert "перегружена" in describe_error(error.value)
    assert "rate-limited upstream" in describe_error(error.value)
    assert agent.messages == []


def test_daily_limit_is_not_retried():
    agent, server = make_agent(limited(DAILY_LIMIT))
    with pytest.raises(OpenRouterError):
        agent.ask("привет")
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "typed, expected",
    [
        ("Побег из \udcd0Шоушенка", "Побег из Шоушенка"),
        ("  Дюна  ", "Дюна"),
        ("Амели", "Амели"),
    ],
)
def test_clean_input_drops_broken_bytes(typed, expected):
    assert clean_input(typed) == expected


def test_model_has_timeout_and_short_retries():
    config = create_model("key", "vendor/model").client.sdk_configuration
    assert config.timeout_ms == 120_000
    assert config.retry_config.backoff.max_elapsed_time <= 15_000


def test_endless_tool_calls_are_stopped():
    agent, _ = make_agent(*[calls(TOP_1994) for _ in range(MAX_STEPS)])
    with pytest.raises(AgentError):
        agent.ask("зациклись")
    assert agent.messages == []


def test_log_shows_selected_tool(caplog):
    caplog.set_level(logging.INFO, logger="src")
    agent, _ = make_agent(calls(TOP_1994), text("ok"))
    agent.ask("лучшие за 1994")
    assert 'Агент выбрал инструмент: top_movies_by_period {"year": 1994}' in caplog.text


def test_setup_logging_enables_info_for_agent_only(tmp_path):
    setup_logging(tmp_path / "agent.log")
    assert logging.getLogger("src.agent").isEnabledFor(logging.INFO)
    # httpx на INFO пишет URL вместе с ключом TMDB
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)


def test_langfuse_trace_structure():
    LANGFUSE.flush()
    EXPORTER.clear()
    agent, _ = make_agent(calls(TOP_1994), text("итог"))
    agent.ask("лучшие за 1994")
    LANGFUSE.flush()
    spans = {s.name: s for s in EXPORTER.get_finished_spans()}
    assert set(spans) == {"movie-agent", "llm-step-1", "top_movies_by_period", "llm-step-2"}

    root = spans.pop("movie-agent")
    assert root.parent is None
    assert all(s.parent.span_id == root.context.span_id for s in spans.values())
    kinds = {n: s.attributes["langfuse.observation.type"] for n, s in spans.items()}
    assert kinds == {
        "llm-step-1": "generation",
        "top_movies_by_period": "tool",
        "llm-step-2": "generation",
    }
    for span in (root, *spans.values()):
        assert span.attributes["session.id"] == agent.thread_id

    attributes = spans["llm-step-1"].attributes
    usage = json.loads(attributes["langfuse.observation.usage_details"])
    assert usage == {"input": 6, "input_cached_tokens": 4, "output": 5}
    assert json.loads(attributes["langfuse.observation.cost_details"]) == {"total": 0.002}


def test_dialog_continues_after_restart(memory):
    server = FakeOpenRouter(text("один"), text("два"), text("три"))
    first = restart(server, memory)
    first.reset()
    first.ask("первый")

    second = restart(server, memory)
    assert second.thread_id == first.thread_id
    assert "первый" in resume_note(second)
    second.ask("второй")
    assert roles_and_texts(server.requests[1]) == [
        ("user", "первый"),
        ("assistant", "один"),
        ("user", "второй"),
    ]

    second.reset()
    second.ask("с нуля")
    assert roles_and_texts(server.requests[2]) == [("user", "с нуля")]
    assert restart(server, memory).thread_id == second.thread_id


def test_failed_turns_do_not_reach_history(memory, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    server = FakeOpenRouter(
        text("один"),
        calls(TOP_1994),
        httpx.Response(500, json={}),
        httpx.Response(500, json={}),
        text("два"),
    )
    agent = restart(server, memory)
    agent.reset()
    agent.ask("первый")
    for question in ("сорвётся на инструменте", "сорвётся сразу"):
        with pytest.raises(OpenRouterError):
            agent.ask(question)
    assert agent.ask("второй") == "два"
    assert roles_and_texts(server.requests[-1]) == [
        ("user", "первый"),
        ("assistant", "один"),
        ("user", "второй"),
    ]
    assert [m.text for m in restart(server, memory).messages] == ["первый", "один", "второй", "два"]


def test_new_dialog_has_no_resume_note():
    agent, _ = make_agent()
    assert resume_note(agent) is None
