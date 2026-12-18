"""Fusion de classements par rang réciproque (Reciprocal Rank Fusion).

Les scores BM25 (non bornés) et cosinus (entre -1 et 1) ne sont ni sur la même
échelle ni comparables d'une question à l'autre ; les rangs le sont. RRF ne regarde
que les rangs : score(d) = somme sur les listes de 1 / (k + rang de d).
Coût : on perd l'information d'intensité (un premier très net et un premier de
justesse comptent pareil) — d'où D-10 : le score RRF n'est pas une confiance.
"""

from __future__ import annotations

from collections.abc import Sequence


def rrf(listes: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for liste in listes:
        for rang, element in enumerate(liste, 1):
            scores[element] = scores.get(element, 0.0) + 1.0 / (k + rang)
    # Tri stable : à score égal, l'ordre de première apparition est conservé,
    # ce qui rend le résultat déterministe
    return sorted(scores, key=lambda e: -scores[e])
