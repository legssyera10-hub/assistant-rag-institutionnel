import os

import psycopg
import pytest

from src.utils.config import Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings factices : aucun test unitaire ne dépend du .env ni des services."""
    return Settings(
        postgres_host="pg.test",
        postgres_port=5433,
        postgres_db="rag",
        postgres_user="u",
        postgres_password="p",
        cache_dir=tmp_path / "cache",
    )


@pytest.fixture
def db():
    """Connexion à la vraie base, pour les tests marqués `integration`.

    En local, le test est sauté si les services docker ne tournent pas. En CI
    (RAG_REQUIRE_DB=1), une base injoignable fait échouer le test : on ne veut pas
    d'une CI verte parce qu'elle a tout sauté.
    """
    from src.utils.db import connect

    try:
        conn = connect()
    except (psycopg.OperationalError, RuntimeError) as e:
        if os.getenv("RAG_REQUIRE_DB") == "1":
            raise
        pytest.skip(f"PostgreSQL injoignable ({e}) : lancer `docker compose up -d`")
    with conn:
        yield conn
