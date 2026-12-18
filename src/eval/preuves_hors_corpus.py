"""Prépare la validation des candidates `hors_corpus` : pour chacune, les meilleurs
documents trouvés par la recherche, à lire avant de rendre un verdict (guide, § 6).

Usage : python -m src.eval.preuves_hors_corpus [--k 5]
Sortie : data/validation/hors_corpus.md (hors dépôt : contient des extraits du corpus)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.jeu import _lire_jsonl
from src.eval.recherche import classeur_dense
from src.ingestion.corpus import EXTRACTED
from src.utils.logs import setup_logging

SORTIE = Path("data/validation/hors_corpus.md")


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--config", default="struct-v1")
    args = parser.parse_args()

    candidates = [
        s
        for s in _lire_jsonl(EXTRACTED / "questions_source.jsonl")
        if s["statut"] == "hors_corpus_candidat"
    ]
    docs = {
        d["doc_id"]: d
        for d in map(json.loads, (EXTRACTED / "documents.jsonl").open(encoding="utf-8"))
    }

    class Q:  # le classeur n'a besoin que du texte de la question
        def __init__(self, s):
            self.question = s["question"]

    classements = classeur_dense(args.config)([Q(s) for s in candidates])

    lignes = [f"# Candidates hors_corpus ({len(candidates)})\n"]
    for i, (s, classement) in enumerate(zip(candidates, classements, strict=True), 1):
        lignes.append(f"## {i}. {s['qid']} — {s['question']}\n")
        lignes.append(f"Codes d'origine : {', '.join(s['meta']['codes_origine'])}\n")
        for doc_id in classement[: args.k]:
            d = docs[doc_id]
            texte = " ".join(d["texte"].split())[:400]
            lignes.append(f"- **{doc_id}** {d['titre']}\n  > {texte}\n")
        lignes.append("")
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text("\n".join(lignes), encoding="utf-8")
    print(f"{SORTIE} : {len(candidates)} candidates")


if __name__ == "__main__":
    main()
