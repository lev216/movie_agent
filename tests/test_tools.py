from datetime import date
from functools import partial
from types import SimpleNamespace
from typing import get_args

import httpx
import pytest
from fakes import FakeTMDB, movie, person
from langchain_core.utils.function_calling import convert_to_openai_tool

from src.errors import ToolInputError
from src.omdb import OMDbClient
from src.tmdb import GENRES, Genre, TMDBClient, TMDBError
from src.tools import TOOLS, ToolContext, _months_before


def omdb_reply(request):
    return httpx.Response(
        200,
        json={
            "Response": "True",
            "Awards": "Won 11 Oscars",
            "Ratings": [{"Source": "Internet Movie Database", "Value": "7.9/10"}],
        },
    )


def make_context(movies, **fake_options):
    fake = FakeTMDB(movies, **fake_options)
    tmdb = TMDBClient("key", transport=fake.transport)
    omdb = OMDbClient("key", transport=httpx.MockTransport(omdb_reply))
    return ToolContext(tmdb, omdb, today=lambda: date(2026, 3, 31)), fake


def make(movies, **fake_options):
    """Функции инструментов напрямую, с уже подставленным контекстом."""
    context, fake = make_context(movies, **fake_options)
    runtime = SimpleNamespace(context=context)
    return SimpleNamespace(**{t.name: partial(t.func, runtime=runtime) for t in TOOLS}), fake


TITANICS = [
    movie(10, "Титаник", 1997, 25000, director=(2, "James Cameron"), lead=(1, "Leonardo DiCaprio")),
    movie(11, "Титаник", 1953, 150),
    movie(12, "Титаник", 1943, 60, country="DE"),
    movie(13, "Титаник", 2012, 0),
    movie(14, "Титаник 2", 2010, 300),
]


def test_single_match_returns_full_card():
    tools, _ = make([movie(1, "Интерстеллар", 2014)])
    result = tools.find_movie("интерстеллар")
    card = result["movie"]
    assert result["status"] == "found"
    assert len(card["cast"]) == 7
    assert card["director"] == ["Someone"]
    assert card["runtime_minutes"] == 120
    assert card["awards"] == "Won 11 Oscars"
    assert card["other_ratings"] == {"Internet Movie Database": "7.9/10"}


def test_same_titles_need_clarification():
    tools, _ = make(TITANICS)
    result = tools.find_movie("Титаник")
    assert result["status"] == "ambiguous"
    assert [o["tmdb_id"] for o in result["options"]] == [10, 11, 12]
    assert result["options"][0]["lead_actor"] == "Leonardo DiCaprio"


@pytest.mark.parametrize(
    "details, expected",
    [
        ({"year": 1953}, 11),
        ({"country": "de"}, 12),
        ({"actor": "Леонардо ДиКаприо"}, 10),
        ({"director": "Cameron"}, 10),
        ({"year": 2012}, 13),
        ({"tmdb_id": 14}, 14),
    ],
)
def test_clarification_selects_movie(details, expected):
    tools, _ = make(TITANICS)
    result = tools.find_movie("Титаник", **details)
    assert result["status"] == "found"
    assert result["movie"]["tmdb_id"] == expected


def test_wrong_details_offer_options_instead_of_guessing():
    tools, _ = make([movie(1, "Интерстеллар", 2014)])
    for details in ({"year": 2010}, {"country": "FR"}):
        result = tools.find_movie("Интерстеллар", **details)
        assert result["status"] == "ambiguous"
        assert result["note"]


def test_not_found():
    tools, _ = make([])
    assert tools.find_movie("абракадабра")["status"] == "not_found"


def test_theme_batches_do_not_repeat_and_end():
    movies = [movie(i, f"M{i}", 2000, rating=9 - i / 10) for i in range(1, 24)]
    tools, _ = make(movies)
    offset, shown = 0, []
    while offset is not None:
        result = tools.search_by_theme(genres=["comedy"], offset=offset)
        shown += [m["tmdb_id"] for m in result["movies"]]
        offset = result["next_offset"]
    assert shown == list(range(1, 24))


def test_batch_across_tmdb_pages():
    tools, _ = make([movie(i, f"M{i}", 2000, rating=9 - i / 10) for i in range(1, 31)])
    result = tools.search_by_theme(genres=["comedy"], offset=18)
    assert [m["tmdb_id"] for m in result["movies"]] == [19, 20, 21, 22, 23]
    assert [m["position"] for m in result["movies"]] == [19, 20, 21, 22, 23]


def test_theme_filters():
    tools, fake = make([])
    tools.search_by_theme(genres=["comedy", "family"], keywords=["christmas"], year_from=1990)
    query = fake.requests[-1][1]
    assert query["with_genres"] == "35,10751"
    assert query["with_keywords"] == "2"
    assert query["primary_release_date.gte"] == "1990-01-01"


def test_vote_threshold_relaxes_for_small_selections():
    tools, _ = make([movie(1, "Новинка", 2026, votes=40)])
    result = tools.search_by_theme(genres=["comedy"])
    assert result["movies"][0]["tmdb_id"] == 1
    assert result["min_votes"] == 10


@pytest.mark.parametrize(
    "period, start, end",
    [
        ({"last_months": 1}, "2026-02-28", "2026-03-31"),
        ({"last_months": 120}, "2016-03-31", "2026-03-31"),
        ({"year": 1994}, "1994-01-01", "1994-12-31"),
        ({"year": 2026}, "2026-01-01", "2026-03-31"),
        ({"year_from": 1990, "year_to": 1999}, "1990-01-01", "1999-12-31"),
    ],
)
def test_periods(period, start, end):
    tools, fake = make([])
    result = tools.top_movies_by_period(**period)
    assert result["period"] == {"from": start, "to": end}
    assert fake.requests[-1][1]["primary_release_date.gte"] == start


@pytest.mark.parametrize(
    "method, arguments",
    [
        ("search_by_theme", {}),
        ("search_by_theme", {"keywords": ["qwerty"]}),
        ("search_by_theme", {"genres": ["comedy"], "offset": -5}),
        ("top_movies_by_period", {}),
        ("top_movies_by_period", {"year": 1994, "last_months": 12}),
        ("top_movies_by_period", {"year": 2050}),
        ("top_movies_by_period", {"year_from": 2000, "year_to": 1990}),
        ("find_movie", {"title": " "}),
    ],
)
def test_bad_arguments(method, arguments):
    tools, _ = make([])
    with pytest.raises(ToolInputError):
        getattr(tools, method)(**arguments)


def test_schema_is_built_from_signature():
    schemas = {t.name: convert_to_openai_tool(t)["function"] for t in TOOLS}
    assert list(schemas) == [
        "find_movie",
        "search_by_theme",
        "top_movies_by_period",
        "similar_movies",
        "director_movies",
        "actor_movies",
    ]
    for tool in TOOLS:
        schema = schemas[tool.name]
        assert schema["description"]
        assert "runtime" not in schema["parameters"]["properties"]
        assert all("description" in p for p in schema["parameters"]["properties"].values())
    assert schemas["find_movie"]["parameters"]["required"] == ["title"]
    assert schemas["director_movies"]["parameters"]["required"] == ["name"]
    assert "required" not in schemas["similar_movies"]["parameters"]


def test_genre_names_match_ids():
    assert set(get_args(Genre)) == set(GENRES)


def test_months_before_handles_short_months():
    assert _months_before(date(2024, 3, 31), 1) == date(2024, 2, 29)
    assert _months_before(date(2026, 1, 15), 1) == date(2025, 12, 15)


def test_errors_do_not_leak_keys(caplog):
    def fail(request):
        return httpx.Response(401, json={})

    tmdb = TMDBClient("secret-key", transport=httpx.MockTransport(fail))
    with pytest.raises(TMDBError) as error:
        tmdb.get("/movie/1")
    assert "secret-key" not in str(error.value)

    omdb = OMDbClient("secret-key", transport=httpx.MockTransport(fail))
    assert omdb.extras("tt1")["awards"] is None
    assert "secret-key" not in caplog.text


def test_long_token_goes_to_header():
    def check(request):
        assert request.headers["Authorization"] == "Bearer eyJabc"
        assert "api_key" not in request.url.params
        return httpx.Response(200, json={"ok": True})

    assert TMDBClient("eyJabc", transport=httpx.MockTransport(check)).get("/x") == {"ok": True}


def titles(result):
    return [m["title"] for m in result["movies"]]


CAMERON = (2, "James Cameron")
CAMERON_FILMS = [
    movie(20, "Титаник", 1997, 25000, 7.9, director=CAMERON),
    movie(21, "Аватар", 2009, 30000, 7.6, director=CAMERON),
    movie(22, "Терминатор 2", 1991, 12000, 8.1, director=CAMERON),
    movie(23, "Чужие", 1986, 9000, 7.9, director=CAMERON),
    movie(24, "Бездна", 1989, 3000, 7.4, director=CAMERON),
    movie(25, "Пиранья 2", 1982, 400, 9.5, director=CAMERON),
    movie(26, "Аватар 4", 2029, 0, 0, director=CAMERON),
    movie(27, "Документалка", 2005, 5, 9.9, director=CAMERON),
]


def test_director_movies_best_known_first_then_obscure():
    tools, _ = make(CAMERON_FILMS)
    first = tools.director_movies("Cameron")
    assert first["person"] == {"person_id": 2, "name": "James Cameron"}
    assert titles(first) == ["Терминатор 2", "Титаник", "Чужие", "Аватар", "Бездна"]
    assert first["next_offset"] == 5
    second = tools.director_movies("Cameron", offset=first["next_offset"])
    assert titles(second) == ["Пиранья 2", "Документалка"]
    assert [m["position"] for m in second["movies"]] == [6, 7]
    assert second["total"] == 7
    assert second["next_offset"] is None


def test_actor_movies_show_role_and_skip_cameos():
    leo = (1, "Леонардо ДиКаприо")
    tools, _ = make(
        [
            movie(30, "Начало", 2010, 35000, 8.4, lead=leo, role="Кобб"),
            movie(31, "Отступники", 2006, 15000, 8.2, lead=leo, role="Билли"),
            movie(32, "О кино", 2015, 50, 7.0, lead=leo, role="Himself"),
        ]
    )
    result = tools.actor_movies("ДиКаприо")
    assert titles(result) == ["Начало", "Отступники"]
    assert result["movies"][0]["character"] == "Кобб"


def test_director_preferred_over_namesake_of_other_profession():
    jonathan = person(40, "Jonathan Nolan", "Writing", popularity=30)
    christopher = person(41, "Christopher Nolan", "Directing", popularity=20)
    tools, _ = make(
        [movie(42, "Начало", 2010, director=(41, "Christopher Nolan"))],
        people=[jonathan, christopher],
    )
    result = tools.director_movies("Nolan")
    assert result["person"]["name"] == "Christopher Nolan"
    assert titles(result) == ["Начало"]


def test_namesakes_need_clarification():
    namesakes = [
        person(50, "Chris Evans", popularity=40, known_for=["Мстители"]),
        person(51, "Chris Evans", popularity=30, known_for=["Другой фильм"]),
        person(52, "Chris Evans", popularity=1),
    ]
    films = [movie(53, "Мстители", 2012, lead=(50, "Chris Evans"))]
    tools, _ = make(films, people=namesakes)
    result = tools.actor_movies("Chris Evans")
    assert result["status"] == "ambiguous"
    assert [o["person_id"] for o in result["options"]] == [50, 51]
    assert result["options"][0]["known_for"] == ["Мстители"]
    assert titles(tools.actor_movies("Chris Evans", person_id=50)) == ["Мстители"]


def test_person_without_such_movies():
    tools, _ = make(CAMERON_FILMS)
    assert tools.actor_movies("James Cameron")["status"] == "not_found"
    assert tools.director_movies("Нет такого")["status"] == "not_found"


SIMILAR = [
    movie(60, "Дюна", 2021, 12000),
    movie(61, "Дюна", 1984, 3000),
    movie(62, "Дюна", 2000, 50),
    *[movie(70 + i, f"Похожий {i}", 2000 + i, 1000) for i in range(7)],
    movie(80, "Неизвестный", 2010, 3),
    movie(81, "Будущий", 2030, 0),
]


def test_similar_movies_by_id_in_batches():
    recommended = [80, 81, 60, *range(70, 77)]
    tools, _ = make(SIMILAR, recommendations={60: recommended})
    first = tools.similar_movies(tmdb_id=60)
    assert first["based_on"] == {"tmdb_id": 60, "title": "Дюна", "year": 2021}
    assert titles(first) == [f"Похожий {i}" for i in range(5)]
    second = tools.similar_movies(tmdb_id=60, offset=first["next_offset"])
    assert titles(second) == ["Похожий 5", "Похожий 6"]
    assert second["next_offset"] is None


def test_similar_movies_by_title_asks_which_one():
    tools, _ = make(SIMILAR)
    result = tools.similar_movies(title="Дюна")
    assert result["status"] == "ambiguous"
    # у версии 2000 года слишком мало голосов, чтобы считать её вариантом
    assert [o["tmdb_id"] for o in result["options"]] == [60, 61]


def test_similar_movies_by_title_picks_the_famous_one():
    tools, _ = make(TITANICS, recommendations={10: [14]})
    result = tools.similar_movies(title="Титаник")
    assert result["based_on"]["year"] == 1997
    assert titles(result) == ["Титаник 2"]


def test_similar_movies_fall_back_to_similar():
    tools, fake = make(SIMILAR[:4])
    result = tools.similar_movies(tmdb_id=61)
    assert titles(result) == ["Дюна", "Дюна", "Похожий 0"]
    assert any(path.endswith("/similar") for path, _ in fake.requests)
