"""Découpage d'une réponse en affirmations élémentaires, chacune avec ses citations.

Le plan prévoyait une décomposition par le LLM. Elle n'est pas retenue (D-59) : le
quota gratuit (20 appels par jour) est pris par l'évaluation, et les réponses de
Gemini sont courtes, une phrase ou une puce par idée, chacune suivie de ses
citations. Un découpage par règles suffit, et il est déterministe et gratuit.

Règles :
- une affirmation = une ligne, puis une phrase dans la ligne ;
- ses citations sont les identifiants entre crochets qu'elle contient ;
- une phrase sans citation (phrase d'introduction, « Oui, … ») hérite de toutes les
  citations de la réponse : elle doit être soutenue par l'une d'elles ;
- un fragment de moins de trois mots (« Non. ») n'est pas une affirmation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.generation.prompt import _CROCHETS, extraire_citations

# Fin de phrase : ponctuation forte suivie d'un espace. Les abréviations courantes
# du droit belge (« art. 248 », « al. 2 ») ne coupent pas.
_ABREVIATIONS = ("art", "al", "cf", "ex", "n", "no", "p", "par", "ch", "liv", "tit")
_FIN_PHRASE = re.compile(r"(?<=[.!?؟])\s+")
_PUCE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_MARKDOWN = re.compile(r"[*_#`>]+")
_ESPACES = re.compile(r"\s+")
MIN_MOTS = 3


@dataclass(frozen=True)
class Affirmation:
    texte: str  # sans citations ni mise en forme : c'est l'hypothèse du NLI
    citations: tuple[str, ...]
    herite: bool  # sans citation propre : citations de toute la réponse


def _phrases(ligne: str) -> list[str]:
    morceaux = _FIN_PHRASE.split(ligne)
    phrases: list[str] = []
    for m in morceaux:
        precedent = phrases[-1] if phrases else ""
        dernier_mot = re.findall(r"(\w+)\.$", precedent)
        if dernier_mot and dernier_mot[0].lower() in _ABREVIATIONS:
            phrases[-1] = f"{precedent} {m}"
        else:
            phrases.append(m)
    return phrases


def _nettoyer(texte: str) -> str:
    texte = _CROCHETS.sub(" ", texte)
    texte = _PUCE.sub("", texte)
    texte = _MARKDOWN.sub("", texte)
    texte = _ESPACES.sub(" ", texte).strip()
    # ponctuation restée seule après le retrait des citations : « loyer . » → « loyer. »
    return re.sub(r"\s+([.,،])", r"\1", texte)


def decomposer(reponse: str) -> list[Affirmation]:
    """Affirmations de la réponse, dans l'ordre. Une phrase dont la citation est
    placée juste après le point (« … loyer. [bsard:648] ») garde sa citation."""
    toutes = tuple(extraire_citations(reponse))
    affirmations: list[Affirmation] = []
    for ligne in reponse.splitlines():
        phrases = _phrases(ligne.strip())
        # une citation isolée après un point revient à la phrase précédente
        fusionnees: list[str] = []
        for p in phrases:
            if fusionnees and not _nettoyer(p).strip(" .") and extraire_citations(p):
                fusionnees[-1] += " " + p
            else:
                fusionnees.append(p)
        for p in fusionnees:
            texte = _nettoyer(p)
            if len(texte.split()) < MIN_MOTS:
                continue
            propres = tuple(extraire_citations(p))
            affirmations.append(
                Affirmation(texte, propres or toutes, herite=not propres)
            )
    return affirmations
