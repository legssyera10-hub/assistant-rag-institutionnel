"""Chaîne complète pour une question, dans l'ordre de l'architecture cible :
recherche → décision d'abstention → génération ancrée → contrôle des citations →
vérification d'attribution (jour 8 : part des affirmations soutenues par les
articles qu'elles citent, renvoyée dans `faithfulness`, sans bloquer la réponse).

La décision d'abstention a lieu AVANT le LLM : une question sous le seuil ne
consomme aucun appel (le quota gratuit est de 20 par jour, D-48). Toute abstention
renvoie les meilleurs passages trouvés, pour que l'utilisateur juge par lui-même.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from src.abstention.decision import Decideur
from src.abstention.signaux import signaux
from src.api.schemas import Abstention, Latences, Repondu, Source
from src.generation.llm import LLMIndisponible
from src.generation.prompt import Source as SourceDoc
from src.generation.repondre import K_SOURCES, Assistant
from src.retrieval.pipeline import Recherche, detecter_langue
from src.verification.attribution import verifier

log = logging.getLogger(__name__)

LONGUEUR_EXTRAIT = 600  # caractères ; le texte entier est servi par /documents

EXPLICATIONS = {
    "confiance_insuffisante": (
        "La confiance dans les passages trouvés ({c:.0%}) est sous le seuil fixé "
        "pour cette langue ({s:.0%}). Le système préfère ne pas répondre ; voici ce "
        "qu'il a trouvé."
    ),
    "information_absente": (
        "Les passages les plus pertinents ne contiennent pas la réponse, d'après le "
        "modèle de langage."
    ),
    "citations_invalides": (
        "La réponse générée ne s'appuyait pas sur des sources vérifiables : elle n'est "
        "pas affichée."
    ),
    "llm_indisponible": (
        "Le modèle de langage est indisponible pour le moment (quota gratuit atteint "
        "ou panne). Voici les passages trouvés."
    ),
}


def _ms(secondes: float) -> int:
    return round(secondes * 1000)


class Service:
    def __init__(
        self,
        recherche: Recherche,
        assistant: Assistant,
        decideur: Decideur,
        *,
        journal: Callable[[dict], None] | None = None,
        juge=None,
        k: int = K_SOURCES,
    ):
        self.recherche = recherche
        self.assistant = assistant
        self.decideur = decideur
        self.journal = journal
        self.juge = juge  # None : pas de vérification (faithfulness à null)
        self.k = k

    @classmethod
    def depuis_config(cls) -> Service:
        """Construit la chaîne réelle (index, modèles, Gemini, décideur, journal)."""
        from src.api.ops import JournalPostgres
        from src.generation.llm import ClientLLM
        from src.utils.config import get_settings

        settings = get_settings()
        from src.index import embeddings
        from src.retrieval import reranking
        from src.verification import nli

        recherche = Recherche(cache_dir=settings.cache_dir)
        # Modèles chargés au démarrage : sinon la première question non mise en
        # cache paie ~20 s de chargement (mesuré)
        embeddings.charger_modele()
        reranking.charger_modele()
        nli.charger_modele()
        assistant = Assistant(recherche, ClientLLM(cache_dir=settings.cache_dir))
        return cls(
            recherche,
            assistant,
            Decideur.lire(),
            journal=JournalPostgres(),
            juge=nli.JugeNLI(cache_dir=settings.cache_dir),
        )

    def document(self, doc_id: str) -> SourceDoc | None:
        return self.assistant.sources.get(doc_id)

    def _source(self, doc_id: str, citee: bool = False) -> Source:
        s = self.assistant.sources[doc_id]
        extrait = s.texte
        if len(extrait) > LONGUEUR_EXTRAIT:
            extrait = extrait[:LONGUEUR_EXTRAIT].rsplit(" ", 1)[0] + " […]"
        return Source(doc_id=doc_id, titre=s.titre, extrait=extrait, citee=citee)

    def demander(
        self, question: str, langue: str | None = None
    ) -> Repondu | Abstention:
        t0 = time.perf_counter()
        langue = langue or detecter_langue(question)
        resultats = self.recherche.classer(question, langue)
        t_recherche = time.perf_counter() - t0
        confiance = self.decideur.confiance(signaux(resultats), langue)
        seuil = self.decideur.seuil(langue)
        top = [r.doc_id for r in resultats[: self.k]]
        trace = {
            "question": question,
            "langue": langue,
            "confiance": confiance,
            "seuil": seuil if seuil != float("inf") else None,
            "latence_recherche_ms": _ms(t_recherche),
            "llm_appele": False,
            "modele_llm": self.assistant.llm.modele,
        }

        def abstention(motif: str, t_llm: float = 0.0) -> Abstention:
            r = Abstention(
                langue=langue,
                motif=motif,
                explication=EXPLICATIONS[motif].format(c=confiance, s=seuil),
                confiance=confiance,
                seuil=seuil,
                meilleurs_passages=[self._source(d) for d in top],
                latence_ms=Latences(
                    recherche=_ms(t_recherche),
                    llm=_ms(t_llm),
                    total=_ms(time.perf_counter() - t0),
                ),
            )
            self._journaliser(
                {**trace, "statut": "abstention", "motif": motif, "sources": top}, r
            )
            return r

        if confiance < seuil:
            return abstention("confiance_insuffisante")

        trace["llm_appele"] = True
        try:
            rep = self.assistant.repondre(question, langue, resultats=resultats)
        except LLMIndisponible as e:
            log.warning("Gemini indisponible (%s) : abstention technique", e)
            return abstention("llm_indisponible")
        trace |= {
            "llm_depuis_cache": rep.depuis_cache,
            "latence_llm_ms": _ms(rep.latence_llm_s),
            "tokens_entree": rep.tokens_entree,
            "tokens_sortie": rep.tokens_sortie,
            "citations": rep.citations,
        }
        if rep.abstention or rep.marqueur_present:
            return abstention("information_absente", rep.latence_llm_s)
        if not rep.citations or rep.citations_hors_sources:
            return abstention("citations_invalides", rep.latence_llm_s)

        cites = set(rep.citations)
        faithfulness = self._verifier(rep)
        trace["faithfulness"] = faithfulness
        r = Repondu(
            langue=langue,
            reponse=rep.texte.strip(),
            confiance=confiance,
            seuil=seuil,
            sources=[self._source(d, d in cites) for d in rep.sources],
            faithfulness=faithfulness,
            latence_ms=Latences(
                recherche=_ms(t_recherche),
                llm=_ms(rep.latence_llm_s),
                total=_ms(time.perf_counter() - t0),
            ),
        )
        self._journaliser({**trace, "statut": "repondu", "sources": rep.sources}, r)
        return r

    def _verifier(self, rep) -> float | None:
        """Une panne du vérificateur ne doit pas faire perdre la réponse."""
        if self.juge is None:
            return None
        fournies = {d: self.assistant.sources[d] for d in rep.sources}
        try:
            return verifier(rep.texte, fournies, self.juge).faithfulness
        except Exception:
            log.exception("Vérification d'attribution impossible")
            return None

    def _journaliser(self, trace: dict, reponse: Repondu | Abstention) -> None:
        if self.journal is None:
            return
        trace["latence_totale_ms"] = reponse.latence_ms.total
        self.journal(trace)
