"""Découpage structurel des documents en passages.

Règle : un article = un passage. On ne fusionne jamais deux articles, même courts
(médiane BSARD : 101 tokens), car l'article est l'unité de citation. Seuls les
documents trop longs pour e5 (512 tokens) sont découpés, en préférant dans l'ordre :

1. une frontière de structure : « § 2 », « B. », « 3° », début de ligne numérotée ;
2. une fin de phrase ;
3. à défaut, une coupe à la longueur maximale, avec recouvrement (seul cas où l'on
   duplique du texte, puisque la coupe tombe au milieu d'une idée).

Tout est exprimé en positions de caractères dans le texte ORIGINAL : un passage est
toujours un extrait exact de son document, ce qui rend les citations vérifiables et
permet de tester qu'une ancre (extrait de réponse) tombe dans un passage.
"""

from __future__ import annotations

import bisect
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

# Tokeniseur : texte → positions (début, fin) de chaque token dans le texte.
# En production, le tokenizer d'e5 ; dans les tests, un découpage par espaces.
Tokeniseur = Callable[[str], list[tuple[int, int]]]

STRUCTURE = re.compile(
    r"§\s*\d+"  # § 1er, § 2
    r"|(?<=[.;:])\s*[A-Z]\.\s"  # « … légal.B. » : sous-division lettrée après un point
    r"|(?<=[\s.;:])\d+°"  # énumérations 1°, 2°
)
PHRASE = re.compile(r"(?<=[.;:!?؟۔])\s+")


@dataclass(frozen=True)
class ConfigDecoupage:
    nom: str = "struct-v1"
    cible: int = 300  # tokens visés pour un morceau d'un document long
    max_tokens: int = 380  # plafond du texte seul, hors en-tête et préfixe
    recouvrement: float = 0.15  # seulement pour les coupes forcées


@dataclass(frozen=True)
class Passage:
    passage_id: str
    doc_id: str
    ordre: int
    char_debut: int
    char_fin: int
    texte: str
    n_tokens: int


def passage_id(config: str, doc_id: str, ordre: int) -> str:
    h = hashlib.sha256(f"{config}\x1f{doc_id}\x1f{ordre}".encode()).hexdigest()
    return f"p_{h[:16]}"


def _frontieres(texte: str, motif: re.Pattern, spans) -> list[int]:
    """Indices de tokens où commence une frontière du motif."""
    debuts = [d for d, _ in spans]
    sortie = set()
    for m in motif.finditer(texte):
        pos = m.start() if motif is STRUCTURE else m.end()
        i = bisect.bisect_left(debuts, pos)
        if 0 < i < len(spans):
            sortie.add(i)
    return sorted(sortie)


def _meilleure_coupe(frontieres: list[int], lo: int, hi: int) -> int | None:
    """La frontière la plus tardive dans ]lo, hi], ou None."""
    j = bisect.bisect_right(frontieres, hi) - 1
    if j >= 0 and frontieres[j] > lo:
        return frontieres[j]
    return None


def decouper_texte(
    texte: str, tokeniseur: Tokeniseur, config: ConfigDecoupage, max_tokens: int
) -> list[tuple[int, int, int]]:
    """Retourne des morceaux (char_debut, char_fin, n_tokens) couvrant le texte."""
    spans = tokeniseur(texte)
    n = len(spans)
    if n == 0:
        return []
    if n <= max_tokens:
        return [(spans[0][0], spans[-1][1], n)]

    structure = _frontieres(texte, STRUCTURE, spans)
    phrases = _frontieres(texte, PHRASE, spans)
    cible = min(config.cible, max_tokens)
    plancher = cible // 2  # pas de morceau ridiculement court avant une frontière
    pas_recouvrement = int(max_tokens * config.recouvrement)

    morceaux, i = [], 0
    while i < n:
        if n - i <= max_tokens:
            fin, suivant = n, n
        else:
            lo, hi = i + plancher, i + max_tokens
            coupe = _meilleure_coupe(structure, lo, hi) or _meilleure_coupe(
                phrases, lo, hi
            )
            if coupe is not None:
                fin, suivant = coupe, coupe
            else:  # coupe forcée : on recule le début suivant pour garder du contexte
                fin, suivant = hi, hi - pas_recouvrement
        morceaux.append((spans[i][0], spans[fin - 1][1], fin - i))
        i = suivant
    return morceaux


def decouper(
    doc_id: str,
    texte: str,
    tokeniseur: Tokeniseur,
    config: ConfigDecoupage,
    max_tokens: int | None = None,
) -> list[Passage]:
    """Découpe un document. `max_tokens` peut être abaissé par l'appelant pour laisser
    la place à l'en-tête du document dans la limite d'e5."""
    plafond = min(config.max_tokens, max_tokens or config.max_tokens)
    return [
        Passage(
            passage_id=passage_id(config.nom, doc_id, k),
            doc_id=doc_id,
            ordre=k,
            char_debut=d,
            char_fin=f,
            texte=texte[d:f],
            n_tokens=nt,
        )
        for k, (d, f, nt) in enumerate(
            decouper_texte(texte, tokeniseur, config, plafond)
        )
    ]
