"""Observabilité : une ligne par requête dans `ops.requetes`.

Au bout de quelques jours d'usage, on connaît le taux d'abstention réel, la latence
médiane par étape et la consommation de tokens. Un échec d'écriture ne doit jamais
faire échouer la réponse : il est seulement journalisé.

Les questions posées sont stockées en clair, dans la base locale du projet.
"""

from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)

SCHEMA = """
CREATE SCHEMA IF NOT EXISTS ops;
CREATE TABLE IF NOT EXISTS ops.requetes (
    id                  BIGSERIAL PRIMARY KEY,
    horodatage          TIMESTAMPTZ NOT NULL DEFAULT now(),
    question            TEXT NOT NULL,
    langue              TEXT NOT NULL,
    statut              TEXT NOT NULL,        -- repondu | abstention
    motif               TEXT,                 -- motif d'abstention
    confiance           DOUBLE PRECISION,
    seuil               DOUBLE PRECISION,
    latence_recherche_ms INT,
    latence_llm_ms      INT,
    latence_totale_ms   INT,
    llm_appele          BOOLEAN NOT NULL,
    llm_depuis_cache    BOOLEAN,
    tokens_entree       INT,
    tokens_sortie       INT,
    modele_llm          TEXT,
    sources             JSONB NOT NULL DEFAULT '[]',
    citations           JSONB NOT NULL DEFAULT '[]',
    faithfulness        DOUBLE PRECISION      -- jour 8
);
CREATE INDEX IF NOT EXISTS requetes_horodatage ON ops.requetes (horodatage);
"""

COLONNES = (
    "question",
    "langue",
    "statut",
    "motif",
    "confiance",
    "seuil",
    "latence_recherche_ms",
    "latence_llm_ms",
    "latence_totale_ms",
    "llm_appele",
    "llm_depuis_cache",
    "tokens_entree",
    "tokens_sortie",
    "modele_llm",
    "sources",
    "citations",
    "faithfulness",
)


def creer_schema(conn) -> None:
    conn.execute(SCHEMA)


def inserer(conn, ligne: dict) -> int:
    valeurs = [
        (
            json.dumps(ligne.get(c, []), ensure_ascii=False)
            if c in ("sources", "citations")
            else ligne.get(c)
        )
        for c in COLONNES
    ]
    (id_,) = conn.execute(
        f"INSERT INTO ops.requetes ({', '.join(COLONNES)}) "
        f"VALUES ({', '.join(['%s'] * len(COLONNES))}) RETURNING id",
        valeurs,
    ).fetchone()
    return id_


class JournalPostgres:
    """Ouvre une connexion par écriture : simple, et une base momentanément
    injoignable ne bloque pas l'API."""

    def __init__(self) -> None:
        from src.utils.db import connect

        self._connect = connect
        with connect() as conn:
            creer_schema(conn)

    def __call__(self, ligne: dict) -> None:
        try:
            with self._connect() as conn:
                inserer(conn, ligne)
        except Exception:  # noqa: BLE001 — l'observabilité ne casse pas la réponse
            log.exception("Écriture dans ops.requetes impossible")
