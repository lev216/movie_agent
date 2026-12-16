"""Инструменты агента. Схему для модели LangChain строит из сигнатуры и docstring."""

import re
from calendar import monthrange
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any

from langchain.tools import ToolRuntime, tool
from pydantic import Field

from .errors import ToolInputError
from .omdb import OMDbClient
from .tmdb import GENRES, MAX_PAGE, PAGE_SIZE, Genre, TMDBClient, TMDBError

BATCH = 5
CAST_SIZE = 7
MAX_CANDIDATES = 20
MAX_OPTIONS = 8
OBSCURE_VOTES = 10

VOTE_THRESHOLDS = (1000, 300, 100, 30, 10)
ENOUGH_RESULTS = 20

# Фильм или человек с той же строкой поиска считается равноправным вариантом, если у него
# не меньше этой доли голосов (популярности) лидера. Иначе берём лидера без уточнений.
MOVIE_RIVAL_SHARE = 0.1
PERSON_RIVAL_SHARE = 0.5
# В фильмографии сначала идут известные фильмы: у них не меньше этой доли голосов
# самого популярного фильма человека. Остальные следуют за ними, тоже по рейтингу.
WELL_KNOWN_SHARE = 0.05
RECOMMENDATION_PAGES = 2
SELF_ROLE = re.compile(r"\b(?:self|himself|herself|себя)\b", re.IGNORECASE)

GENRE_NAMES = {genre_id: name for name, genre_id in GENRES.items()}

Offset = Annotated[
    int | None,
    Field(
        description=(
            "Сколько фильмов этой подборки уже показано. Для первой порции не указывай. "
            "Если пользователю ничего не понравилось или он просит ещё, повтори вызов с теми же "
            "остальными параметрами и offset = next_offset из прошлого результата."
        )
    ),
]


@dataclass(frozen=True)
class ToolContext:
    """То, что нужно инструментам, но не должно быть видно модели."""

    tmdb: TMDBClient
    omdb: OMDbClient
    today: Callable[[], date] = date.today


Runtime = ToolRuntime[ToolContext]


@tool
def find_movie(
    title: Annotated[str, Field(description="Название на русском или языке оригинала, без года.")],
    runtime: Runtime,
    year: Annotated[int | None, Field(description="Год выхода, если известен.")] = None,
    country: Annotated[
        str | None,
        Field(description="Страна производства, код ISO 3166-1 из двух букв: US, FR, RU."),
    ] = None,
    actor: Annotated[str | None, Field(description="Имя актёра из фильма.")] = None,
    director: Annotated[str | None, Field(description="Имя режиссёра.")] = None,
    tmdb_id: Annotated[
        int | None,
        Field(description="Точный id фильма из прошлых результатов инструментов."),
    ] = None,
) -> dict:
    """Находит конкретный фильм по названию и возвращает карточку.

    В карточке описание, рейтинг, режиссёр, главные актёры, длительность и награды.
    Если подходит несколько фильмов, возвращает status=ambiguous и список вариантов: тогда спроси
    у пользователя, какой нужен, и вызови инструмент снова с tmdb_id выбранного варианта.
    Если фильм уже встречался в диалоге и его id известен, сразу передавай tmdb_id.
    """
    context = runtime.context
    tmdb = context.tmdb
    if tmdb_id is not None:
        return {"status": "found", "movie": _card(context, tmdb.movie(tmdb_id))}
    if not title.strip():
        raise ToolInputError("Нужно название фильма или tmdb_id")

    found = tmdb.search_movies(title, year)
    note = None
    if not found and year is not None:
        found = tmdb.search_movies(title)
        note = f"За {year} год ничего не найдено, это варианты за другие годы."
    if not found:
        return {"status": "not_found", "hint": "Попробуй оригинальное название."}

    wanted = _normalize(title)
    same_title = [
        m for m in found if wanted in (_normalize(m["title"]), _normalize(m["original_title"]))
    ]
    pool = sorted(same_title or found, key=lambda m: m["vote_count"], reverse=True)
    movies = _load(tmdb, pool[:MAX_CANDIDATES])

    if not movies:
        return {"status": "not_found", "hint": "Попробуй оригинальное название."}

    if country or actor or director:
        matching = _filter(tmdb, movies, country, actor, director)
        if matching:
            movies = matching
        else:
            details = "Ни один фильм не подошёл под страну/актёра/режиссёра."
            note = f"{note} {details}" if note else details

    if len(movies) > 1:
        known = [m for m in movies if m["vote_count"] >= OBSCURE_VOTES]
        movies = known or movies
    if len(movies) == 1 and note is None:
        return {"status": "found", "movie": _card(context, movies[0])}

    result = {
        "status": "ambiguous",
        "exact_title_match": bool(same_title),
        "options": [_option(m) for m in movies[:MAX_OPTIONS]],
    }
    if len(movies) > MAX_OPTIONS:
        result["not_shown"] = len(movies) - MAX_OPTIONS
    if note:
        result["note"] = note
    return result


def _load(tmdb: TMDBClient, movies: list[dict]) -> list[dict]:
    def load(movie: dict) -> dict | None:
        try:
            return tmdb.movie(movie["id"])
        except TMDBError as error:
            if error.status == 404:
                return None
            raise

    with ThreadPoolExecutor(max_workers=8) as pool:
        return [movie for movie in pool.map(load, movies) if movie]


def _filter(
    tmdb: TMDBClient,
    movies: list[dict],
    country: str | None,
    actor: str | None,
    director: str | None,
) -> list[dict]:
    if country:
        code = country.upper()
        movies = [m for m in movies if code in _country_codes(m)]
    if actor:
        movies = _with_person(tmdb, movies, actor, lambda m: m["credits"]["cast"])
    if director:
        movies = _with_person(tmdb, movies, director, _directors)
    return movies


def _with_person(
    tmdb: TMDBClient, movies: list[dict], name: str, people: Callable[[dict], list[dict]]
) -> list[dict]:
    ids = tmdb.person_ids(name)
    wanted = _normalize(name)
    return [
        m
        for m in movies
        if any(p["id"] in ids or wanted in _normalize(p["name"]) for p in people(m))
    ]


def _option(movie: dict) -> dict:
    cast = movie["credits"]["cast"]
    return {
        "tmdb_id": movie["id"],
        "title": movie["title"],
        "original_title": movie["original_title"],
        "year": _year(movie),
        "countries": [c["name"] for c in movie["production_countries"]],
        "director": [p["name"] for p in _directors(movie)],
        "lead_actor": cast[0]["name"] if cast else None,
    }


def _card(context: ToolContext, movie: dict) -> dict:
    overview = movie["overview"]
    if not overview:
        overview = context.tmdb.movie(movie["id"], language="en-US")["overview"]
    return {
        "tmdb_id": movie["id"],
        "title": movie["title"],
        "original_title": movie["original_title"],
        "release_date": movie["release_date"] or None,
        "runtime_minutes": movie["runtime"] or None,
        "genres": [g["name"] for g in movie["genres"]],
        "countries": [c["name"] for c in movie["production_countries"]],
        "overview": overview or None,
        **_rating(movie),
        "director": [p["name"] for p in _directors(movie)],
        "cast": [
            {"name": p["name"], "character": p["character"] or None}
            for p in movie["credits"]["cast"][:CAST_SIZE]
        ],
        **context.omdb.extras(movie["external_ids"].get("imdb_id")),
        "url": f"https://www.themoviedb.org/movie/{movie['id']}",
    }


@tool
def search_by_theme(
    runtime: Runtime,
    genres: Annotated[
        list[Genre] | None,
        Field(description="Фильм должен относиться ко всем указанным жанрам."),
    ] = None,
    keywords: Annotated[
        list[str] | None,
        Field(
            description=(
                "Темы, которых нет среди жанров: короткие ключевые слова TMDB на английском, "
                "например christmas, time travel, heist. Фильм должен подходить под все, "
                "поэтому обычно достаточно одного."
            )
        ),
    ] = None,
    year_from: Annotated[int | None, Field(description="Год выхода не раньше.")] = None,
    year_to: Annotated[int | None, Field(description="Год выхода не позже.")] = None,
    offset: Offset = None,
) -> dict:
    """Подбирает 5 лучших по рейтингу фильмов по жанру и/или тематике.

    Примеры: комедия, военный, про Рождество, про космос. Можно ограничить годами выхода.
    Используй, когда пользователь называет жанр или тему, в том числе вместе с периодом
    («комедии 90-х»).
    """
    context = runtime.context
    if not genres and not keywords:
        raise ToolInputError("Укажи хотя бы один жанр или ключевое слово")
    keyword_ids = {word: context.tmdb.keyword_id(word) for word in keywords or []}
    missing = [word for word, keyword_id in keyword_ids.items() if keyword_id is None]
    if missing:
        raise ToolInputError(
            f"В TMDB нет ключевых слов {missing}. Подбери другие на английском или убери их."
        )

    filters: dict[str, Any] = {}
    if genres:
        filters["with_genres"] = ",".join(str(GENRES[g]) for g in genres)
    if keyword_ids:
        filters["with_keywords"] = ",".join(str(i) for i in keyword_ids.values())
    if year_from is not None or year_to is not None:
        filters.update(_years(context.today(), year_from, year_to))
    return _best(context.tmdb, filters, offset or 0)


@tool
def top_movies_by_period(
    runtime: Runtime,
    last_months: Annotated[
        int | None,
        Field(
            description=(
                "Длина периода до сегодняшнего дня в месяцах: месяц 1, год 12, пятилетие 60, "
                "десятилетие 120."
            )
        ),
    ] = None,
    year: Annotated[int | None, Field(description="Конкретный год, например 1994.")] = None,
    year_from: Annotated[int | None, Field(description="Начало диапазона лет.")] = None,
    year_to: Annotated[int | None, Field(description="Конец диапазона лет.")] = None,
    offset: Offset = None,
) -> dict:
    """Возвращает 5 лучших по рейтингу фильмов за период без привязки к жанру или теме.

    Период задаётся одним способом: last_months для «за последний ...», year для конкретного
    года, year_from и year_to для диапазона лет.
    """
    context = runtime.context
    has_range = year_from is not None or year_to is not None
    if sum((last_months is not None, year is not None, has_range)) != 1:
        raise ToolInputError("Укажи ровно одно: last_months, year или year_from/year_to")

    if last_months is not None:
        if last_months < 1:
            raise ToolInputError("last_months должен быть не меньше 1")
        today = context.today()
        filters = _dates(_months_before(today, last_months), today)
    elif year is not None:
        filters = _years(context.today(), year, year)
    else:
        filters = _years(context.today(), year_from, year_to)

    return {
        "period": {
            "from": filters.get("primary_release_date.gte"),
            "to": filters["primary_release_date.lte"],
        },
        **_best(context.tmdb, filters, offset or 0),
    }


def _years(today: date, year_from: int | None, year_to: int | None) -> dict[str, str]:
    for value in (year_from, year_to):
        if value is not None and not 1895 <= value <= today.year:
            raise ToolInputError(f"Год должен быть от 1895 до {today.year}, а не {value}")
    if year_from is not None and year_to is not None and year_from > year_to:
        raise ToolInputError("year_from больше year_to")
    start = date(year_from, 1, 1) if year_from is not None else None
    end = date(year_to, 12, 31) if year_to is not None else today
    return _dates(start, min(end, today))


def _best(tmdb: TMDBClient, filters: dict[str, Any], offset: int) -> dict:
    if offset < 0:
        raise ToolInputError("offset не может быть отрицательным")

    for min_votes in VOTE_THRESHOLDS:
        query = {
            **filters,
            "sort_by": "vote_average.desc",
            "vote_count.gte": min_votes,
        }
        first_page = tmdb.discover(page=1, **query)
        if first_page["total_results"] >= ENOUGH_RESULTS:
            break

    total = min(first_page["total_results"], MAX_PAGE * PAGE_SIZE)
    movies: list[dict] = []
    last_needed = min(offset + BATCH, total)
    if offset < total:
        for page in range(offset // PAGE_SIZE + 1, (last_needed - 1) // PAGE_SIZE + 2):
            data = first_page if page == 1 else tmdb.discover(page=page, **query)
            movies += data["results"]
        start = offset % PAGE_SIZE
        movies = movies[start : start + BATCH]

    return {
        "movies": [_brief(m, offset + number) for number, m in enumerate(movies, start=1)],
        "total": total,
        "min_votes": min_votes,
        "next_offset": last_needed if last_needed < total else None,
    }


def _brief(movie: dict, position: int) -> dict:
    """Фильм в подборке: всё, что есть в списках TMDB без отдельного запроса за деталями."""
    return {
        "position": position,
        "tmdb_id": movie["id"],
        "title": movie["title"],
        "original_title": movie["original_title"],
        "year": _year(movie),
        "genres": [GENRE_NAMES[g] for g in movie["genre_ids"] if g in GENRE_NAMES],
        "overview": movie["overview"] or None,
        **_rating(movie),
    }


def _paged(movies: list[dict], offset: int | None, **extra: Callable[[dict], Any]) -> dict:
    """Порция из BATCH фильмов уже отсортированного списка. extra - дополнительные поля."""
    offset = offset or 0
    if offset < 0:
        raise ToolInputError("offset не может быть отрицательным")
    batch = movies[offset : offset + BATCH]
    end = offset + len(batch)
    return {
        "movies": [
            {**_brief(m, offset + number), **{key: get(m) for key, get in extra.items()}}
            for number, m in enumerate(batch, start=1)
        ],
        "total": len(movies),
        "next_offset": end if end < len(movies) else None,
    }


@tool
def similar_movies(
    runtime: Runtime,
    title: Annotated[
        str | None, Field(description="Название фильма на русском или языке оригинала, без года.")
    ] = None,
    year: Annotated[int | None, Field(description="Год выхода, если известен.")] = None,
    tmdb_id: Annotated[
        int | None,
        Field(description="Точный id фильма из прошлых результатов инструментов."),
    ] = None,
    offset: Offset = None,
) -> dict:
    """Подбирает фильмы, похожие на указанный, по 5 за раз.

    Это рекомендации TMDB: фильмы, которые нравятся тем же зрителям, по убыванию сходства.
    В based_on указан фильм, для которого подобраны похожие. Если фильм уже встречался
    в диалоге, передавай его tmdb_id. Если по названию подходит несколько фильмов, вернёт
    status=ambiguous: спроси пользователя, какой нужен, и вызови снова с tmdb_id.
    """
    context = runtime.context
    tmdb = context.tmdb
    if tmdb_id is None:
        if not title or not title.strip():
            raise ToolInputError("Нужно название фильма или tmdb_id")
        found = _movie_by_title(tmdb, title, year)
        if "status" in found:
            return found
        base = found
    else:
        base = tmdb.movie(tmdb_id)

    today = context.today().isoformat()
    movies = _released(tmdb.recommendations(base["id"], RECOMMENDATION_PAGES), today)
    if not movies:
        movies = _released(tmdb.similar(base["id"]), today)
    known = [m for m in movies if m["id"] != base["id"] and m["vote_count"] >= OBSCURE_VOTES]
    return {
        "based_on": {"tmdb_id": base["id"], "title": base["title"], "year": _year(base)},
        **_paged(known, offset),
    }


def _movie_by_title(tmdb: TMDBClient, title: str, year: int | None) -> dict:
    """Самый известный фильм с таким названием или status=ambiguous, если таких несколько."""
    found = tmdb.search_movies(title, year, pages=1)
    if not found:
        return {"status": "not_found", "hint": "Попробуй оригинальное название."}
    wanted = _normalize(title)
    same_title = [
        m for m in found if wanted in (_normalize(m["title"]), _normalize(m["original_title"]))
    ]
    pool = sorted(same_title or found, key=lambda m: m["vote_count"], reverse=True)
    leader = pool[0]
    rivals = [
        m
        for m in pool[1:]
        if m["vote_count"] >= max(OBSCURE_VOTES, leader["vote_count"] * MOVIE_RIVAL_SHARE)
    ]
    if not rivals:
        return leader
    return {
        "status": "ambiguous",
        "options": [
            {
                "tmdb_id": m["id"],
                "title": m["title"],
                "original_title": m["original_title"],
                "year": _year(m),
                "overview": m["overview"] or None,
            }
            for m in [leader, *rivals][:MAX_OPTIONS]
        ],
    }


Name = Annotated[str, Field(description="Имя на русском или латиницей, можно только фамилию.")]
PersonId = Annotated[
    int | None,
    Field(description="Точный person_id из прошлых результатов, если людей было несколько."),
]


@tool
def director_movies(
    name: Name, runtime: Runtime, person_id: PersonId = None, offset: Offset = None
) -> dict:
    """Возвращает лучшие по рейтингу фильмы режиссёра, по 5 за раз.

    Сначала идут его известные фильмы, затем малоизвестные. Если под имя подходит несколько
    людей, вернёт status=ambiguous: спроси пользователя, кто нужен, и вызови снова с person_id.
    """
    return _person_movies(runtime.context, name, person_id, offset, "Directing")


@tool
def actor_movies(
    name: Name, runtime: Runtime, person_id: PersonId = None, offset: Offset = None
) -> dict:
    """Возвращает лучшие по рейтингу фильмы с актёром или актрисой, по 5 за раз.

    У каждого фильма указана роль. Сначала идут известные фильмы, затем малоизвестные.
    Если под имя подходит несколько людей, вернёт status=ambiguous: спроси пользователя,
    кто нужен, и вызови снова с person_id.
    """
    return _person_movies(runtime.context, name, person_id, offset, "Acting")


def _person_movies(
    context: ToolContext, name: str, person_id: int | None, offset: int | None, department: str
) -> dict:
    tmdb = context.tmdb
    if person_id is not None:
        person = tmdb.person(person_id)
    else:
        if not name.strip():
            raise ToolInputError("Нужно имя или person_id")
        found = _person_by_name(tmdb, name, department)
        if "status" in found:
            return found
        person = found

    credits = tmdb.movie_credits(person["id"])
    if department == "Directing":
        works = [m for m in credits["crew"] if m.get("job") == "Director"]
        extra: dict[str, Callable[[dict], Any]] = {}
    else:
        works = [m for m in credits["cast"] if not SELF_ROLE.search(m.get("character") or "")]
        extra = {"character": lambda m: m.get("character") or None}

    unique = list({m["id"]: m for m in works}.values())
    movies = _released(unique, context.today().isoformat())
    about = {"person_id": person["id"], "name": person["name"]}
    if not movies:
        role = "режиссёр" if department == "Directing" else "актёр"
        return {
            "status": "not_found",
            "person": about,
            "hint": f"В TMDB нет фильмов, где {role} - этот человек.",
        }
    return {"person": about, **_paged(_by_rating(movies), offset, **extra)}


def _person_by_name(tmdb: TMDBClient, name: str, department: str) -> dict:
    people = tmdb.search_people(name)
    if not people:
        return {"status": "not_found", "hint": "Попробуй написать имя латиницей."}
    fitting = [p for p in people if p.get("known_for_department") == department] or people
    fitting.sort(key=lambda p: p.get("popularity", 0), reverse=True)
    leader = fitting[0]
    rivals = [
        p
        for p in fitting[1:]
        if p.get("popularity", 0) >= leader.get("popularity", 0) * PERSON_RIVAL_SHARE
    ]
    if not rivals:
        return leader
    return {
        "status": "ambiguous",
        "options": [
            {
                "person_id": p["id"],
                "name": p["name"],
                "department": p.get("known_for_department"),
                "known_for": [w.get("title") or w.get("name") for w in p.get("known_for", [])[:3]],
            }
            for p in [leader, *rivals][:MAX_OPTIONS]
        ],
    }


def _by_rating(movies: list[dict]) -> list[dict]:
    """По рейтингу внутри трёх ступеней: известные фильмы, малоизвестные, почти без оценок."""
    most_votes = max(m["vote_count"] for m in movies)
    well_known = max(OBSCURE_VOTES, most_votes * WELL_KNOWN_SHARE)

    def tier(movie: dict) -> int:
        votes = movie["vote_count"]
        return 0 if votes >= well_known else 1 if votes >= OBSCURE_VOTES else 2

    return sorted(movies, key=lambda m: (tier(m), -m["vote_average"]))


def _released(movies: list[dict], today: str) -> list[dict]:
    return [m for m in movies if m.get("release_date") and m["release_date"] <= today]


def _normalize(text: str) -> str:
    """Сравнение названий без учёта регистра, пунктуации и ё/е."""
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def _year(movie: dict) -> int | None:
    released = movie.get("release_date")
    return int(released[:4]) if released else None


def _rating(movie: dict) -> dict:
    votes = movie["vote_count"]
    return {"rating": round(movie["vote_average"], 1) if votes else None, "votes": votes}


def _directors(movie: dict) -> list[dict]:
    return [p for p in movie["credits"]["crew"] if p["job"] == "Director"]


def _country_codes(movie: dict) -> set[str]:
    produced = {c["iso_3166_1"] for c in movie["production_countries"]}
    return produced | set(movie.get("origin_country") or [])


def _dates(start: date | None, end: date) -> dict[str, str]:
    filters = {"primary_release_date.lte": end.isoformat()}
    if start is not None:
        filters["primary_release_date.gte"] = start.isoformat()
    return filters


def _months_before(day: date, months: int) -> date:
    index = day.year * 12 + day.month - 1 - months
    year, month = index // 12, index % 12 + 1
    if year < 1870:
        return date(1870, 1, 1)
    return date(year, month, min(day.day, monthrange(year, month)[1]))


TOOLS = [
    find_movie,
    search_by_theme,
    top_movies_by_period,
    similar_movies,
    director_movies,
    actor_movies,
]
