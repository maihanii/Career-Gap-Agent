"""Shared pytest setup: tests use a temporary SQLite database, never the real one."""

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def test_database(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("db") / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite+pysqlite:///{db_file}"

    from module1.database import get_engine, initialize_database

    get_engine.cache_clear()
    initialize_database()

    yield

    get_engine().dispose()