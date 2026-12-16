"""Тонкий клиент TMDB API v3."""

import time
from typing import Any, Literal

import httpx

BASE_URL = "https://api.themoviedb.org/3"
PAGE_SIZE = 20
MAX_PAGE = 500
ATTEMPTS = 3

Genre = Literal[
    "action",
    "adventure",
    "animation",
    "comedy",
    "crime",
    "documentary",
    "drama",
    "family",
    "fantasy",
    "history",
    "horror",
    "music",
    "mystery",
    "romance",
    "science_fiction",
    "thriller",
    "tv_movie",
    "war",
    "western",
]

# Список жанров фильмов TMDB (GET /genre/movie/list).
GENRES: dict[Genre, int] = {
    "action": 28,
    "adventure": 12,
    "animation": 16,
    "comedy": 35,
    "crime": 80,
    "documentary": 99,
    "drama": 18,
    "family": 10751,
    "fantasy": 14,
    "history": 36,
    "horror": 27,
    "music": 10402,
    "mystery": 9648,
    "romance": 10749,
    "science_fiction": 878,
    "thriller": 53,
    "tv_movie": 10770,
    "war": 10752,
    "western": 37,
}


class TMDBError(Exception):
    """Ошибка TMDB. Текст не содержит URL: в нём может быть ключ API."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class TMDBClient:
    def __init__(
        self,
        api_key: str,
        language: str = "ru-RU",
        transport: httpx.BaseTransport | None = None,
    ):
        headers = {"Accept": "application/json"}
        params = {}
        if api_key.startswith("eyJ"):
            headers["Authorization"] = f"Bearer {api_key}"
        else:
            params["api_key"] = api_key
        self.language = language
        self._http = httpx.Client(headers=headers, params=params, timeout=15, transport=transport)

    def close(self) -> None:
        self._http.close()

    def get(self, path: str, **params: Any) -> dict[str, Any]:
        query = {"language": self.language}
        query.update({k: v for k, v in params.items() if v is not None})

        for attempt in range(1, ATTEMPTS + 1):
            last = attempt == ATTEMPTS
            try:
                response = self._http.get(BASE_URL + path, params=query)
            except httpx.TransportError as error:
                if last:
                    raise TMDBError(f"TMDB недоступен ({type(error).__name__})") from None
                time.sleep(attempt)
                continue
            retryable = response.status_code == 429 or response.status_code >= 500
            if last or not retryable:
                break
            time.sleep(attempt)

        if response.status_code == 401:
            raise TMDBError("TMDB отклонил ключ API: проверьте TMDB_API_KEY", 401)
        if response.status_code == 404:
            raise TMDBError("В TMDB нет такой записи", 404)
        if response.is_error:
            raise TMDBError(f"TMDB вернул ошибку {response.status_code}", response.status_code)
        try:
            return response.json()
        except ValueError:
            raise TMDBError("TMDB вернул ответ не в формате JSON") from None

    def search_movies(self, query: str, year: int | None = None, pages: int = 2) -> list[dict]:
        found: list[dict] = []
        for page in range(1, pages + 1):
            data = self.get(
                "/search/movie",
                query=query,
                primary_release_year=year,
                include_adult="false",
                page=page,
            )
            found += data["results"]
            if page >= data["total_pages"]:
                break
        return found

    def movie(self, movie_id: int, language: str | None = None) -> dict:
        return self.get(
            f"/movie/{movie_id}", append_to_response="credits,external_ids", language=language
        )

    def search_people(self, name: str) -> list[dict]:
        """Поиск TMDB понимает имена и на русском, и на латинице."""
        return self.get("/search/person", query=name, include_adult="false")["results"]

    def person_ids(self, name: str) -> set[int]:
        return {p["id"] for p in self.search_people(name)}

    def person(self, person_id: int) -> dict:
        return self.get(f"/person/{person_id}")

    def movie_credits(self, person_id: int) -> dict:
        """Фильмография: cast - роли, crew - работа в съёмочной группе, в том числе режиссура."""
        return self.get(f"/person/{person_id}/movie_credits")

    def recommendations(self, movie_id: int, pages: int = 2) -> list[dict]:
        """Фильмы, которые TMDB советует посмотреть после этого, по убыванию сходства."""
        found: list[dict] = []
        for page in range(1, pages + 1):
            data = self.get(f"/movie/{movie_id}/recommendations", page=page)
            found += data["results"]
            if page >= data["total_pages"]:
                break
        return found

    def similar(self, movie_id: int) -> list[dict]:
        """Похожие по жанрам и ключевым словам. Запасной вариант, если рекомендаций нет."""
        return self.get(f"/movie/{movie_id}/similar")["results"]

    def keyword_id(self, name: str) -> int | None:
        results = self.get("/search/keyword", query=name)["results"]
        for keyword in results:
            if keyword["name"].casefold() == name.casefold():
                return keyword["id"]
        return results[0]["id"] if results else None

    def discover(self, page: int = 1, **filters: Any) -> dict:
        return self.get(
            "/discover/movie",
            include_adult="false",
            include_video="false",
            page=page,
            **filters,
        )
