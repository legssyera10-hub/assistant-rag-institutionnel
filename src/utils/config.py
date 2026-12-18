"""Configuration centralisée, lue depuis les variables d'environnement (.env en local).

Aucun identifiant n'est écrit en dur dans le code : tout passe par ici.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import find_dotenv, load_dotenv


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Variable d'environnement manquante : {name} (voir .env.example)"
        )
    return value


@dataclass(frozen=True)
class Settings:
    postgres_host: str
    postgres_port: int
    postgres_db: str
    postgres_user: str
    postgres_password: str
    mlflow_tracking_uri: str = "http://localhost:5001"
    cache_dir: Path = Path("data/cache")

    @classmethod
    def from_env(cls) -> Settings:
        # .env cherché depuis le dossier courant (racine du projet).
        # override=False : une variable déjà définie (CI, docker compose) gagne sur .env
        load_dotenv(find_dotenv(usecwd=True), override=False)
        return cls(
            postgres_host=os.getenv("POSTGRES_HOST", "localhost"),
            postgres_port=int(os.getenv("POSTGRES_PORT", "5433")),
            postgres_db=os.getenv("POSTGRES_DB", "rag"),
            postgres_user=_require("POSTGRES_USER"),
            postgres_password=_require("POSTGRES_PASSWORD"),
            mlflow_tracking_uri=os.getenv(
                "MLFLOW_TRACKING_URI", "http://localhost:5001"
            ),
            cache_dir=Path(os.getenv("RAG_CACHE_DIR", "data/cache")),
        )

    @property
    def postgres_dsn(self) -> str:
        """Chaîne de connexion libpq, pour psycopg 3."""
        return (
            f"host={self.postgres_host} port={self.postgres_port} "
            f"dbname={self.postgres_db} user={self.postgres_user} "
            f"password={self.postgres_password} connect_timeout=10"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
