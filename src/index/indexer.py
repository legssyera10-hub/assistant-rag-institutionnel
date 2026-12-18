"""Indexation : documents extraits → passages normalisés et vectorisés dans pgvector.

Usage : python -m src.index.indexer [--limite N]

Rejouable : une configuration déjà indexée est remplacée en entier (transaction
unique), et les vecteurs déjà calculés viennent du cache disque.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from src.index import embeddings as emb
from src.index.decoupage import ConfigDecoupage, Passage, decouper
from src.ingestion.corpus import EXTRACTED
from src.ingestion.normalisation import normaliser
from src.utils.config import get_settings
from src.utils.db import connect
from src.utils.logs import setup_logging

log = logging.getLogger(__name__)

SCHEMA = Path(__file__).with_name("schema.sql")

# En-tête ajouté devant le texte pour l'embedding seulement (pas dans `texte`) : la
# référence BSARD (« Art. 655, Code Civil (Livre II…) ») et son chemin thématique
# portent le code et le sujet, que l'article seul ne dit pas. EgyLaw n'a pas de titre
# informatif. Son apport sera mesuré au jour 5 (avec / sans en-tête).
ENTETES = {
    "bsard": lambda d: f"{d['titre']} — {d['section']}" if d["section"] else d["titre"],
    "egylaw": lambda d: "",
}
MARGE_TOKENS = (
    4  # [CLS], [SEP] et l'écart possible entre tokeniser par morceaux et en entier
)


def texte_a_vectoriser(entete: str, texte: str) -> str:
    return f"{entete}\n{texte}" if entete else texte


def preparer(
    docs: list[dict], tokeniseur, config: ConfigDecoupage
) -> list[tuple[dict, Passage, str]]:
    """Découpe chaque document ; retourne (document, passage, texte à vectoriser).

    Le plafond de tokens du texte est abaissé de la taille de l'en-tête et du préfixe,
    pour que l'ensemble tienne dans les 512 tokens d'e5 sans troncature silencieuse.
    """
    sortie = []
    for d in docs:
        entete = ENTETES[d["source"]](d)
        n_entete = len(tokeniseur(emb.PREFIXE_PASSAGE + texte_a_vectoriser(entete, "")))
        plafond = emb.LIMITE_TOKENS - MARGE_TOKENS - n_entete
        if plafond < 64:  # en-tête démesuré : on le sacrifie plutôt que le texte
            entete, plafond = "", emb.LIMITE_TOKENS - MARGE_TOKENS - 4
        for p in decouper(d["doc_id"], d["texte"], tokeniseur, config, plafond):
            sortie.append((d, p, texte_a_vectoriser(entete, p.texte)))
    return sortie


def charger_documents(limite: int | None = None) -> tuple[list[dict], str]:
    chemin = EXTRACTED / "documents.jsonl"
    brut = chemin.read_bytes()
    docs = [json.loads(ligne) for ligne in brut.decode("utf-8").splitlines()]
    if limite:  # pour un essai rapide ; on garde les deux langues
        docs = [d for d in docs if d["langue"] == "fr"][:limite] + [
            d for d in docs if d["langue"] == "ar"
        ][:limite]
    return docs, hashlib.sha256(brut).hexdigest()


def ecrire(conn, config: ConfigDecoupage, hash_extraction, docs, lignes, vecteurs):
    register_vector(conn)
    conn.execute(SCHEMA.read_text(encoding="utf-8"))
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO documents
                 (doc_id, source, langue, titre, section, n_car, meta)
               VALUES (%s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (doc_id) DO UPDATE SET titre = EXCLUDED.titre,
                 section = EXCLUDED.section, n_car = EXCLUDED.n_car,
                 meta = EXCLUDED.meta""",
            [
                (
                    d["doc_id"],
                    d["source"],
                    d["langue"],
                    d["titre"],
                    d["section"],
                    len(d["texte"]),
                    Jsonb(d["meta"]),
                )
                for d in docs
            ],
        )
        # Remplacement complet de la configuration (les passages suivent en cascade)
        cur.execute("DELETE FROM indexations WHERE config = %s", (config.nom,))
        cur.execute(
            """INSERT INTO indexations
               (config, hash_extraction, modele, revision, parametres, n_passages)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (
                config.nom,
                hash_extraction,
                emb.MODELE,
                emb.REVISION,
                Jsonb({**asdict(config), "entete": "titre — section"}),
                len(lignes),
            ),
        )
        # COPY binaire : 8 000 lignes en quelques secondes, contre ~2 min 15 s mesurées
        # avec executemany (un aller-retour par ligne)
        with cur.copy(
            """COPY passages (passage_id, config, doc_id, ordre, char_debut, char_fin,
                 langue, texte, texte_norm, n_tokens, embedding)
               FROM STDIN WITH (FORMAT BINARY)"""
        ) as copy:
            copy.set_types(
                ["text"] * 3 + ["int4"] * 3 + ["text"] * 3 + ["int4", "vector"]
            )
            for (d, p, _), v in zip(lignes, vecteurs, strict=True):
                copy.write_row(
                    (
                        p.passage_id,
                        config.nom,
                        p.doc_id,
                        p.ordre,
                        p.char_debut,
                        p.char_fin,
                        d["langue"],
                        p.texte,
                        normaliser(p.texte, d["langue"]),
                        p.n_tokens,
                        np.asarray(v, dtype=np.float32),
                    )
                )


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, help="nombre de documents par langue")
    args = parser.parse_args()

    settings = get_settings()
    config = ConfigDecoupage()
    docs, hash_extraction = charger_documents(args.limite)
    lignes = preparer(docs, emb.tokeniseur(), config)
    decoupes = sum(1 for _, p, _ in lignes if p.ordre == 1)
    log.info(
        "%s documents → %s passages (%s documents découpés en plusieurs)",
        len(docs),
        len(lignes),
        decoupes,
    )
    vecteurs = emb.embed_passages(
        [t for _, _, t in lignes], cache_dir=settings.cache_dir
    )
    with connect(settings) as conn:
        ecrire(conn, config, hash_extraction, docs, lignes, vecteurs)
    log.info("Configuration %s indexée : %s passages", config.nom, len(lignes))


if __name__ == "__main__":
    main()
