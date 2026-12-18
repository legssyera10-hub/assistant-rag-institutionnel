"""Accès à PostgreSQL (psycopg 3)."""

from __future__ import annotations

import psycopg

from src.utils.config import Settings, get_settings


def connect(settings: Settings | None = None) -> psycopg.Connection:
    """Ouvre une connexion à la base du projet. À utiliser en `with connect() as c:`
    (commit à la sortie du bloc, rollback en cas d'exception)."""
    return psycopg.connect((settings or get_settings()).postgres_dsn)
