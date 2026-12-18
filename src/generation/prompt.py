"""Prompt de génération ancrée, ordre des sources, lecture des citations.

Chaque source est identifiée par son doc_id (ex. « bsard:610 ») : c'est
l'identifiant que la recherche, l'évaluation et les annotations utilisent déjà, donc
une citation se vérifie mécaniquement (le document cité figure-t-il parmi les
sources fournies ? est-ce un article pertinent ?). Le plan proposait [doc:page] ;
le corpus est fait d'articles, pas de pages (D-46).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")

MARQUEUR_ABSENCE = "INFORMATION_ABSENTE"
MAX_CARACTERES_SOURCE = 6000  # 62 documents sur 6 375 dépassent (D-46)

GABARIT = """Tu réponds uniquement à partir des sources fournies.

Règles :
- Si les sources ne contiennent pas l'information demandée, réponds exactement :
  {marqueur}
- Chaque affirmation doit être suivie de sa source entre crochets, avec
  l'identifiant exact de la source, par exemple [{exemple}].
- N'ajoute aucune connaissance extérieure, même si tu la crois vraie.
- Réponds dans la langue de la question.

Sources :
{sources}

Question : {question}"""


@dataclass(frozen=True)
class Source:
    doc_id: str
    titre: str  # référence lisible (article, code) ; vide pour EgyLaw
    texte: str


def ordonner_extremites(classes: Sequence[T]) -> list[T]:
    """Lost in the middle : les mieux classées aux deux extrémités, les moins bien au
    centre. [1, 2, 3, 4, 5] → [1, 3, 5, 4, 2] : la 1re en tête, la 2e en dernier.
    (La fonction proposée par le plan ne produit pas cet ordre, D-47.)"""
    return list(classes[0::2]) + list(classes[1::2])[::-1]


ORDRES = {
    "decroissant": lambda classes: list(classes),
    "extremites": ordonner_extremites,
}


def formater_source(s: Source) -> str:
    texte = s.texte
    if len(texte) > MAX_CARACTERES_SOURCE:
        texte = texte[:MAX_CARACTERES_SOURCE] + " […]"
    entete = f"[{s.doc_id}] {s.titre}".rstrip()
    return f"{entete}\n{texte}"


def construire_prompt(question: str, sources: Sequence[Source]) -> str:
    """Les sources sont écrites dans l'ordre reçu : l'ordonnancement est fait avant."""
    return GABARIT.format(
        marqueur=MARQUEUR_ABSENCE,
        exemple=sources[0].doc_id if sources else "bsard:610",
        sources="\n\n".join(formater_source(s) for s in sources),
        question=question.strip(),
    )


_CROCHETS = re.compile(r"\[([^\[\]]{1,200})\]")
_IDENTIFIANT = re.compile(r"^(?:doc\s*:\s*)?((?:bsard|egylaw):[0-9a-f]+)$", re.I)


def extraire_citations(reponse: str) -> list[str]:
    """Identifiants cités, dans l'ordre d'apparition, sans doublon. Accepte
    plusieurs identifiants dans un même crochet ([bsard:1, bsard:2]) et un préfixe
    « doc: » ajouté par le modèle ; ignore les crochets qui ne citent rien."""
    vus: list[str] = []
    for contenu in _CROCHETS.findall(reponse):
        for morceau in re.split(r"[,;]", contenu):
            m = _IDENTIFIANT.match(morceau.strip())
            if m and m.group(1).lower() not in vus:
                vus.append(m.group(1).lower())
    return vus


def est_abstention(reponse: str) -> bool:
    """Abstention au sens strict : le marqueur seul, comme demandé."""
    return reponse.strip().strip(".").strip() == MARQUEUR_ABSENCE


def contient_marqueur(reponse: str) -> bool:
    """Le marqueur apparaît, éventuellement accompagné d'une réponse partielle :
    cas ambigu, compté à part."""
    return MARQUEUR_ABSENCE in reponse
