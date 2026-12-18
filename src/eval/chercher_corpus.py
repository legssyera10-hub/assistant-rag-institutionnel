"""Recherche par mots dans le corpus, pour l'annotation à la main.

Ce n'est PAS le système évalué : un simple filtre « tous les mots présents » sur le
texte normalisé, sans classement. Il sert à trouver l'article qui répond à une
question (et son extrait littéral), ou à vérifier qu'aucun article n'y répond.

Usage : python -m src.eval.chercher_corpus mariage "dix-huit ans" [--langue fr]
        python -m src.eval.chercher_corpus --doc bsard:1010
"""

from __future__ import annotations

import argparse
import json
import sys

from src.ingestion.corpus import EXTRACTED
from src.ingestion.normalisation import normaliser


def charger() -> list[dict]:
    with (EXTRACTED / "documents.jsonl").open(encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f]


def chercher(docs: list[dict], termes: list[str], langue: str | None) -> list[dict]:
    sortie = []
    for d in docs:
        if langue and d["langue"] != langue:
            continue
        texte = normaliser(
            f"{d['titre']} {d['section'] or ''} {d['texte']}", d["langue"]
        )
        if all(normaliser(t, d["langue"]) in texte for t in termes):
            sortie.append(d)
    return sortie


def extrait(d: dict, termes: list[str], largeur: int = 160) -> str:
    norm = normaliser(d["texte"], d["langue"])
    i = norm.find(normaliser(termes[0], d["langue"])) if termes else 0
    debut = max(0, i - largeur // 2)
    # Positions approchées (la normalisation change peu la longueur) : pour lire
    return " ".join(d["texte"][debut : debut + largeur].split())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("termes", nargs="*")
    parser.add_argument("--langue", choices=["fr", "ar"])
    parser.add_argument("--max", type=int, default=20)
    parser.add_argument("--doc", help="affiche un document entier par son doc_id")
    args = parser.parse_args()

    docs = charger()
    if args.doc:
        d = next(d for d in docs if d["doc_id"] == args.doc)
        print(f"{d['doc_id']} | {d['titre']}\n{d['section'] or ''}\n\n{d['texte']}")
        return
    trouves = chercher(docs, args.termes, args.langue)
    print(f"{len(trouves)} document(s) contiennent : {' + '.join(args.termes)}\n")
    for d in trouves[: args.max]:
        print(f"{d['doc_id']} | {d['titre']}\n   …{extrait(d, args.termes)}…\n")


if __name__ == "__main__":
    main()
