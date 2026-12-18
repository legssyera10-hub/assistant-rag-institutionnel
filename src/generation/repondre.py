"""Question → recherche (chaîne retenue) → k meilleures sources ordonnées → LLM →
réponse avec citations vérifiées contre les sources fournies.

Le LLM reçoit l'article entier, pas seulement le passage qui l'a fait remonter : les
articles sont courts (médiane 389 caractères) et un passage isolé d'un article long
peut perdre la condition ou l'exception qui change la réponse (D-46).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.generation.llm import ClientLLM
from src.generation.prompt import (
    ORDRES,
    Source,
    construire_prompt,
    contient_marqueur,
    est_abstention,
    extraire_citations,
)
from src.retrieval.pipeline import Recherche, Resultat, detecter_langue

log = logging.getLogger(__name__)

K_SOURCES = 5  # D-46
DOCUMENTS = Path("corpus/extracted/documents.jsonl")


def charger_sources(chemin: Path = DOCUMENTS) -> dict[str, Source]:
    sources = {}
    with chemin.open(encoding="utf-8") as f:
        for ligne in f:
            d = json.loads(ligne)
            titre = f"{d['titre']} — {d['section']}" if d.get("section") else d["titre"]
            sources[d["doc_id"]] = Source(d["doc_id"], titre, d["texte"])
    return sources


@dataclass
class Reponse:
    question: str
    langue: str
    texte: str
    abstention: bool  # marqueur seul
    marqueur_present: bool  # marqueur, éventuellement avec du texte autour
    citations: list[str]
    citations_hors_sources: list[str]  # citées mais non fournies : invention
    sources: list[str]  # doc_id fournis au LLM, dans l'ordre du prompt
    resultats: list[Resultat] = field(repr=False)  # classement de la recherche
    fin_llm: str = ""
    latence_recherche_s: float = 0.0
    latence_llm_s: float = 0.0
    depuis_cache: bool = False
    tokens_entree: int | None = None
    tokens_sortie: int | None = None


class Assistant:
    def __init__(
        self,
        recherche: Recherche,
        llm: ClientLLM,
        *,
        k: int = K_SOURCES,
        ordre: str = "extremites",
        sources: dict[str, Source] | None = None,
    ):
        if ordre not in ORDRES:
            raise ValueError(f"Ordre inconnu : {ordre!r}")
        self.recherche, self.llm, self.k, self.ordre = recherche, llm, k, ordre
        self.sources = sources if sources is not None else charger_sources()

    def repondre(
        self,
        question: str,
        langue: str | None = None,
        *,
        resultats: list[Resultat] | None = None,
    ) -> Reponse:
        """`resultats` permet de réutiliser un classement déjà calculé (évaluation
        de deux ordres sur la même recherche)."""
        langue = langue or detecter_langue(question)
        t0 = time.perf_counter()
        if resultats is None:
            resultats = self.recherche.classer(question, langue)
        t1 = time.perf_counter()
        retenues = [self.sources[r.doc_id] for r in resultats[: self.k]]
        ordonnees = ORDRES[self.ordre](retenues)
        sortie = self.llm.generer(construire_prompt(question, ordonnees))
        fournis = [s.doc_id for s in ordonnees]
        citations = extraire_citations(sortie.texte)
        return Reponse(
            question=question,
            langue=langue,
            texte=sortie.texte,
            abstention=est_abstention(sortie.texte),
            marqueur_present=contient_marqueur(sortie.texte),
            citations=citations,
            citations_hors_sources=[c for c in citations if c not in fournis],
            sources=fournis,
            resultats=resultats,
            fin_llm=sortie.fin,
            latence_recherche_s=round(t1 - t0, 3),
            latence_llm_s=sortie.latence_s,
            depuis_cache=sortie.depuis_cache,
            tokens_entree=sortie.tokens_entree,
            tokens_sortie=sortie.tokens_sortie,
        )
