"""Recherche lexicale BM25 en mémoire (D-09), avec les configurations morphologiques
de l'expérience arabe.

| Config | Traitement de l'arabe |
|---|---|
| A | texte brut (découpage en mots seulement) |
| B | + normalisation : alef, diacritiques, tatweel, ya, chiffres (défaut) |
| C | B + repli ta marbuta (ة → ه) |
| D | B + racinisation légère : préfixes et suffixes retirés (ISRI pre32/suf32/waw) |
| E | B + racine ISRI (« والمطلقة » → « طلق ») |

Le français suit toujours la même normalisation (`normaliser_fr`) : l'expérience ne
fait varier que l'arabe. La même fonction traite les passages et les questions :
appliquer une normalisation d'un côté seulement ferait chuter les scores sans erreur.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from src.ingestion.normalisation import normaliser_ar, normaliser_fr

CONFIGS_MORPHO = ("A", "B", "C", "D", "E")
_MOTS = re.compile(r"\w+")


@lru_cache(maxsize=1)
def _isri():
    from nltk.stem.isri import ISRIStemmer

    return ISRIStemmer()


@lru_cache(maxsize=200_000)
def _leger(mot: str) -> str:
    s = _isri()
    return s.waw(s.suf32(s.pre32(mot)))


@lru_cache(maxsize=200_000)
def _racine(mot: str) -> str:
    return _isri().stem(mot)


def tokeniser(texte: str, langue: str, morpho: str = "B") -> list[str]:
    if langue == "fr":
        return _MOTS.findall(normaliser_fr(texte))
    if morpho == "A":
        return _MOTS.findall(texte)
    mots = _MOTS.findall(normaliser_ar(texte, fold_ta_marbuta=(morpho == "C")))
    if morpho == "D":
        return [_leger(m) for m in mots]
    if morpho == "E":
        return [_racine(m) for m in mots]
    return mots


class IndexBM25:
    """BM25 Okapi sur une liste de passages. Les paramètres k1 et b sont ceux par
    défaut de la littérature (1,5 et 0,75), non réglés : on compare des méthodes,
    pas des réglages."""

    def __init__(self, passages: list[dict], morpho: str = "B"):
        if morpho not in CONFIGS_MORPHO:
            raise ValueError(f"Configuration morphologique inconnue : {morpho!r}")
        self.morpho = morpho
        self.passages = passages
        self._bm25 = BM25Okapi(
            [tokeniser(p["texte"], p["langue"], morpho) or ["∅"] for p in passages]
        )

    def rechercher(self, question: str, langue: str, k: int = 300) -> list[dict]:
        """Passages classés par score BM25 décroissant ; les scores nuls (aucun mot
        en commun) sont exclus plutôt que classés au hasard."""
        jetons = tokeniser(question, langue, self.morpho)
        if not jetons:
            return []
        scores = self._bm25.get_scores(jetons)
        ordre = np.argsort(-scores, kind="stable")[:k]
        return [
            {**self.passages[i], "score": float(scores[i])}
            for i in ordre
            if scores[i] > 0
        ]
