"""Награды и оценки других сайтов из OMDb: в TMDB этих данных нет. Ключ необязателен."""

import logging

import httpx

log = logging.getLogger(__name__)

ENDPOINT = "https://www.omdbapi.com/"
EMPTY: dict = {"awards": None, "other_ratings": {}}


class OMDbClient:
    def __init__(self, api_key: str | None, transport: httpx.BaseTransport | None = None):
        self._api_key = api_key
        self._http = httpx.Client(timeout=8, transport=transport)

    def close(self) -> None:
        self._http.close()

    def extras(self, imdb_id: str | None) -> dict:
        """Это дополнение к карточке, поэтому любая ошибка даёт пустой результат."""
        if not self._api_key or not imdb_id:
            return EMPTY
        try:
            response = self._http.get(ENDPOINT, params={"apikey": self._api_key, "i": imdb_id})
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as error:
            log.warning("OMDb не ответил для %s: %s", imdb_id, type(error).__name__)
            return EMPTY
        if data.get("Response") != "True":
            log.warning("OMDb не нашёл %s: %s", imdb_id, data.get("Error"))
            return EMPTY
        awards = data.get("Awards")
        return {
            "awards": awards if awards and awards != "N/A" else None,
            "other_ratings": {r["Source"]: r["Value"] for r in data.get("Ratings", [])},
        }
