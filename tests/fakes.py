"""Подставные TMDB и OpenRouter: тесты не ходят в сеть и не требуют ключей."""

import json

import httpx
from langchain_openrouter import ChatOpenRouter
from openrouter import OpenRouter

PEOPLE = {"Леонардо ДиКаприо": 1, "James Cameron": 2}


def movie(
    id, title, year, votes=1000, rating=7.5, director=(9, "Someone"), country="US", lead=(8, "Lead")
):
    extras = [{"id": 100 + i, "name": f"Actor {i}", "character": f"Role {i}"} for i in range(9)]
    return {
        "id": id,
        "title": title,
        "original_title": title,
        "release_date": f"{year}-05-01",
        "vote_count": votes,
        "vote_average": rating,
        "overview": f"О фильме {id}",
        "genre_ids": [35],
        "genres": [{"id": 35, "name": "комедия"}],
        "runtime": 120,
        "production_countries": [{"iso_3166_1": country, "name": country}],
        "origin_country": [country],
        "external_ids": {"imdb_id": f"tt{id}"},
        "credits": {
            "cast": [{"id": lead[0], "name": lead[1], "character": "Hero"}, *extras],
            "crew": [{"id": director[0], "name": director[1], "job": "Director"}],
        },
    }


class FakeTMDB:
    """Повторяет нужную часть TMDB, включая фильтр по году и постраничную выдачу."""

    def __init__(self, movies):
        self.movies = movies
        self.requests = []

    @property
    def transport(self):
        return httpx.MockTransport(self.handle)

    def handle(self, request):
        path = request.url.path.removeprefix("/3")
        q = dict(request.url.params)
        self.requests.append((path, q))
        if path == "/search/movie":
            hits = [m for m in self.movies if q["query"].casefold() in m["title"].casefold()]
            if "primary_release_year" in q:
                hits = [m for m in hits if m["release_date"][:4] == q["primary_release_year"]]
            return self.page(hits, q)
        if path == "/search/person":
            return self.page(
                [{"id": i, "name": n} for n, i in PEOPLE.items() if n == q["query"]], q
            )
        if path == "/search/keyword":
            known = [{"id": 1, "name": "christmas eve"}, {"id": 2, "name": "christmas"}]
            return self.page([k for k in known if q["query"] in k["name"]], q)
        if path == "/discover/movie":
            hits = [m for m in self.movies if m["vote_count"] >= int(q["vote_count.gte"])]
            low, high = (
                q.get("primary_release_date.gte", ""),
                q.get("primary_release_date.lte", "9"),
            )
            hits = [m for m in hits if low <= m["release_date"] <= high]
            return self.page(sorted(hits, key=lambda m: -m["vote_average"]), q)
        for m in self.movies:
            if path == f"/movie/{m['id']}":
                return httpx.Response(200, json=m)
        return httpx.Response(404, json={})

    def page(self, items, q):
        number = int(q.get("page", 1))
        return httpx.Response(
            200,
            json={
                "page": number,
                "results": items[(number - 1) * 20 : number * 20],
                "total_results": len(items),
                "total_pages": max(1, -(-len(items) // 20)),
            },
        )


def text(value):
    return {"content": value}


def call(name, arguments, id="call_1"):
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def calls(*items, **extra):
    return {"content": None, "tool_calls": list(items), **extra}


class FakeOpenRouter:
    """Подставной сервер под настоящим SDK: отдаёт заданные ответы и запоминает запросы."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        client = OpenRouter(
            api_key="key",
            server_url="http://openrouter.test/api/v1",
            retry_config=None,
            client=httpx.Client(transport=httpx.MockTransport(self.handle)),
        )
        self.model = ChatOpenRouter(model="vendor/model", api_key="key", client=client)

    def handle(self, request):
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        message = {"role": "assistant", **reply}
        default = "tool_calls" if "tool_calls" in reply else "stop"
        choice = {"index": 0, "finish_reason": message.pop("finish_reason", default)}
        return httpx.Response(
            200,
            json={
                "id": "gen-1",
                "object": "chat.completion",
                "created": 0,
                "model": "vendor/model",
                "system_fingerprint": None,
                "choices": [{**choice, "message": message}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "prompt_tokens_details": {"cached_tokens": 4},
                    "cost": 0.002,
                },
            },
        )
