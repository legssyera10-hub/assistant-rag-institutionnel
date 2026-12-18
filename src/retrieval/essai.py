"""Essai manuel de la recherche dense, pour regarder des résultats à l'œil.

Usage : python -m src.retrieval.essai "Ma question" [--k 5] [--langue fr]
"""

from __future__ import annotations

import argparse
import sys

from src.index.decoupage import ConfigDecoupage
from src.index.embeddings import embed_question
from src.retrieval.dense import rechercher
from src.utils.config import get_settings
from src.utils.db import connect


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows en cp1252
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--langue", choices=["fr", "ar"])
    parser.add_argument("--config", default=ConfigDecoupage().nom)
    args = parser.parse_args()

    settings = get_settings()
    vecteur = embed_question(args.question, cache_dir=settings.cache_dir)
    with connect(settings) as conn:
        resultats = rechercher(
            conn, vecteur, config=args.config, k=args.k, langue=args.langue
        )
        titres = dict(
            conn.execute(
                "SELECT doc_id, titre FROM documents WHERE doc_id = ANY(%s)",
                ([r.doc_id for r in resultats],),
            ).fetchall()
        )
    print(f"\nQ : {args.question}\n")
    for i, r in enumerate(resultats, 1):
        extrait = " ".join(r.texte.split())[:220]
        print(f"{i}. [{r.score:.3f}] {titres[r.doc_id]}\n   {extrait}…\n")


if __name__ == "__main__":
    main()
