import pytest

from src.utils.config import Settings


def test_variable_obligatoire_manquante(monkeypatch):
    monkeypatch.setattr("src.utils.config.find_dotenv", lambda **_: "")
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    monkeypatch.setenv("POSTGRES_USER", "rag")
    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        Settings.from_env()


def test_dsn_postgres(settings):
    dsn = settings.postgres_dsn
    assert "host=pg.test" in dsn and "port=5433" in dsn and "dbname=rag" in dsn
