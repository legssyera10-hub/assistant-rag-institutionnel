"""Recherche dense : similarité cosinus sur pgvector, parcours exact (D-28)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pgvector.psycopg import register_vector


@dataclass(frozen=True)
class Resultat:
    passage_id: str
    doc_id: str
    score: float  # similarité cosinus, dans [-1, 1]
    texte: str


def rechercher(
    conn, vecteur: list[float], *, config: str, k: int = 10, langue: str | None = None
) -> list[Resultat]:
    register_vector(conn)
    v = np.asarray(vecteur, dtype=np.float32)
    lignes = conn.execute(
        """SELECT passage_id, doc_id, 1 - (embedding <=> %(v)s) AS score, texte
           FROM passages
           WHERE config = %(config)s
             AND (%(langue)s::text IS NULL OR langue = %(langue)s)
           ORDER BY embedding <=> %(v)s, passage_id
           LIMIT %(k)s""",
        {"v": v, "config": config, "k": k, "langue": langue},
    ).fetchall()
    return [Resultat(*ligne) for ligne in lignes]


class IndexDenseMemoire:
    """Les vecteurs d'une configuration chargés une fois en mémoire (8 047 × 384
    float32 = 12 Mo) : une évaluation de 1 582 questions devient un produit
    matriciel au lieu de 1 582 parcours SQL (~4 min mesurées). Même calcul que
    `rechercher` (vecteurs unitaires : cosinus = produit scalaire) et même règle de
    départage (passage_id), vérifiée par un test."""

    def __init__(self, conn, config: str):
        register_vector(conn)
        lignes = conn.execute(
            "SELECT passage_id, doc_id, texte, embedding FROM passages "
            "WHERE config = %s ORDER BY passage_id",
            (config,),
        ).fetchall()
        if not lignes:
            raise RuntimeError(f"Aucun passage pour la configuration {config!r}")
        self.ids = [ligne[0] for ligne in lignes]
        self.docs = [ligne[1] for ligne in lignes]
        self.textes = [ligne[2] for ligne in lignes]
        self.matrice = np.stack([ligne[3] for ligne in lignes]).astype(np.float32)

    def rechercher(self, vecteur: list[float], k: int = 10) -> list[Resultat]:
        scores = self.matrice @ np.asarray(vecteur, dtype=np.float32)
        # Les passages sont triés par passage_id : un tri stable sur -score
        # départage les ex aequo comme le ORDER BY de la version SQL
        ordre = np.argsort(-scores, kind="stable")[:k]
        return [
            Resultat(self.ids[i], self.docs[i], float(scores[i]), self.textes[i])
            for i in ordre
        ]
