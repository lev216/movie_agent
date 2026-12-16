"""Хранилище памяти диалогов: Postgres, а без DATABASE_URL - оперативная память."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection, Error
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from .config import ConfigError

log = logging.getLogger(__name__)

CONNECT_TIMEOUT = 5

MEMORY_ERRORS = (Error, PoolTimeout)


@contextmanager
def open_memory(database_url: str | None) -> Iterator[BaseCheckpointSaver]:
    if not database_url:
        log.warning("DATABASE_URL не задан, диалог забудется после выхода из программы")
        yield InMemorySaver()
        return

    logging.getLogger("psycopg.pool").setLevel(logging.ERROR)
    pool: ConnectionPool[Connection[DictRow]] = ConnectionPool(
        database_url,
        min_size=1,
        max_size=2,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        check=ConnectionPool.check_connection,
        open=False,
    )
    try:
        pool.open(wait=True, timeout=CONNECT_TIMEOUT)
    except PoolTimeout:
        pool.close()
        raise ConfigError(
            "Не удалось подключиться к Postgres из DATABASE_URL. "
            "Запустите базу командой docker compose up -d или проверьте адрес."
        ) from None
    with pool:
        saver = PostgresSaver(pool)
        saver.setup()
        log.info("Память диалогов хранится в Postgres")
        yield saver


def last_thread(memory: BaseCheckpointSaver) -> str | None:
    """Диалог, который менялся последним."""
    if isinstance(memory, PostgresSaver):
        latest = next(iter(memory.list(None, limit=1)), None)
    else:
        latest = max(memory.list(None), key=lambda c: c.checkpoint["id"], default=None)
    return latest.config["configurable"]["thread_id"] if latest else None
