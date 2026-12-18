"""Chaîne de recherche retenue (D-42, D-44) pour UNE question : dense + BM25
(racinisation légère pour l'arabe), fusion RRF des listes de documents, puis
reclassement des premiers documents par le cross-encodeur.

Les index sont chargés une fois à la construction ; `classer` ne fait ensuite que du
calcul. L'évaluation de la recherche et la génération passent par ce même code.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from src.eval.metriques import dedoublonner

log = logging.getLogger(__name__)

PROFONDEUR = 100  # documents classés par question
# 3 passages par document au plus en moyenne : 3 × PROFONDEUR passages suffisent
# pour obtenir PROFONDEUR documents distincts
K_PASSAGES = 3 * PROFONDEUR
N_CANDIDATS_RERANK = 10  # D-44 (30, 20 et 10 mesurés)

_ARABE = re.compile(r"[؀-ۿ]")
_LETTRE = re.compile(r"[^\W\d_]")


def detecter_langue(texte: str) -> str:
    """« ar » si la majorité des lettres sont arabes, sinon « fr ». Suffit pour
    choisir la tokenisation BM25 : le corpus n'a que ces deux langues."""
    lettres = _LETTRE.findall(texte)
    arabes = sum(1 for c in lettres if _ARABE.match(c))
    return "ar" if lettres and arabes / len(lettres) > 0.5 else "fr"


@dataclass(frozen=True)
class Resultat:
    doc_id: str
    passage_id: str  # meilleur passage du document (rang minimal dans une branche)
    rang: int  # 1 = premier
    score_rerank: float | None  # None au-delà des candidats reclassés


class Recherche:
    def __init__(
        self,
        config: str = "struct-v1",
        morpho: str = "D",
        n_candidats: int = N_CANDIDATS_RERANK,
        *,
        cache_dir: Path | None,
    ):
        """`cache_dir=None` : aucun cache (embeddings de la question, scores du
        reranking), pour mesurer la vraie latence."""
        from src.eval.recherche import passages_lexicaux
        from src.retrieval.dense import IndexDenseMemoire
        from src.retrieval.lexical import IndexBM25
        from src.utils.db import connect

        self.n_candidats = n_candidats
        self.cache_dir = cache_dir
        passages = passages_lexicaux(config)
        self.texte_passage = {p["passage_id"]: p["texte"] for p in passages}
        with connect() as conn:
            self.dense = IndexDenseMemoire(conn, config)
        self.lexical = IndexBM25(passages, morpho=morpho)

    def _vecteur(self, question: str) -> list[float]:
        from src.index import embeddings as emb

        if self.cache_dir is None:
            return emb._encoder([emb.PREFIXE_QUESTION + question], 1)[0]
        return emb.embed_question(question, cache_dir=self.cache_dir)

    def classer(
        self, question: str, langue: str, vecteur: list[float] | None = None
    ) -> list[Resultat]:
        from src.retrieval import reranking
        from src.retrieval.hybride import rrf

        if vecteur is None:
            vecteur = self._vecteur(question)
        branches = [
            [
                (r.doc_id, r.passage_id)
                for r in self.dense.rechercher(vecteur, K_PASSAGES)
            ],
            [
                (p["doc_id"], p["passage_id"])
                for p in self.lexical.rechercher(question, langue, K_PASSAGES)
            ],
        ]
        meilleur: dict[str, tuple[int, str]] = {}
        for branche in branches:
            for rang, (doc, pid) in enumerate(branche):
                if doc not in meilleur or rang < meilleur[doc][0]:
                    meilleur[doc] = (rang, pid)
        docs = rrf([dedoublonner([d for d, _ in b])[:PROFONDEUR] for b in branches])[
            :PROFONDEUR
        ]
        candidats = docs[: self.n_candidats]
        scores = (
            reranking.scorer(
                question,
                [self.texte_passage[meilleur[d][1]] for d in candidats],
                cache_dir=self.cache_dir,
            )
            if candidats
            else []
        )
        ordre = sorted(range(len(candidats)), key=lambda i: -scores[i])
        classes = [(candidats[i], scores[i]) for i in ordre] + [
            (d, None) for d in docs[self.n_candidats :]
        ]
        return [
            Resultat(doc, meilleur[doc][1], rang, score)
            for rang, (doc, score) in enumerate(classes, 1)
        ]
