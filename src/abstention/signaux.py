"""Signaux de confiance tirés de la recherche, et cible à prédire (D-49).

Cible : « réponse possible » = la question est répondable ET un article de
référence figure parmi les K_SOURCES documents donnés au LLM. Sinon, la bonne
décision est de s'abstenir : soit la réponse n'est pas dans le corpus, soit la
recherche ne l'a pas trouvée et le LLM n'a rien pour répondre.

Les signaux sont les scores du cross-encodeur (D-44) sur les premiers documents :
un score brut, sa marge sur le deuxième (un score élevé partout signifie que le
système ne discrimine pas) et la moyenne des trois premiers.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.retrieval.pipeline import Resultat

SIGNAUX = ("score_top1", "marge_top1_2", "moyenne_top3")


def signaux(resultats: Sequence[Resultat]) -> dict[str, float]:
    scores = [r.score_rerank for r in resultats if r.score_rerank is not None]
    if len(scores) < 3:
        raise ValueError("Il faut au moins 3 documents reclassés pour les signaux")
    return {
        "score_top1": scores[0],
        "marge_top1_2": scores[0] - scores[1],
        "moyenne_top3": sum(scores[:3]) / 3,
    }


def reponse_possible(
    repondable: bool, pertinents: set[str], resultats: Sequence[Resultat], k: int
) -> bool:
    return repondable and any(r.doc_id in pertinents for r in resultats[:k])
