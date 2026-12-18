"""Faithfulness d'une réponse : part de ses affirmations soutenues par les sources
qu'elles citent (jour 8).

Une affirmation qui cite un identifiant absent des sources fournies au LLM est non
soutenue d'office (citation inventée). Le passage jugé est le texte que le LLM a lu :
les sources citées, tronquées comme dans le prompt.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from src.generation.prompt import MAX_CARACTERES_SOURCE, Source
from src.verification.affirmations import Affirmation, decomposer
from src.verification.nli import Jugement, JugeNLI


@dataclass(frozen=True)
class AffirmationJugee:
    affirmation: Affirmation
    soutenue: bool
    motif: str  # "nli" ou "citation_invalide"
    jugement: Jugement | None


@dataclass(frozen=True)
class Attribution:
    affirmations: list[AffirmationJugee]

    @property
    def faithfulness(self) -> float | None:
        """None si la réponse ne contient aucune affirmation à vérifier."""
        if not self.affirmations:
            return None
        return sum(a.soutenue for a in self.affirmations) / len(self.affirmations)


def premisse(citations: tuple[str, ...], sources: Mapping[str, Source]) -> str:
    return "\n\n".join(
        f"{sources[c].titre}\n{sources[c].texte[:MAX_CARACTERES_SOURCE]}".strip()
        for c in citations
    )


def verifier(
    reponse: str, fournies: Mapping[str, Source], juge: JugeNLI
) -> Attribution:
    """`fournies` : les sources données au LLM pour cette réponse (doc_id → source)."""
    affirmations = decomposer(reponse)
    a_juger = [
        (i, a)
        for i, a in enumerate(affirmations)
        if a.citations and all(c in fournies for c in a.citations)
    ]
    jugements = juge.juger(
        [(premisse(a.citations, fournies), a.texte) for _, a in a_juger]
    )
    par_indice = {i: j for (i, _), j in zip(a_juger, jugements, strict=True)}
    resultats = []
    for i, a in enumerate(affirmations):
        j = par_indice.get(i)
        if j is None:  # aucune citation, ou une citation hors des sources fournies
            resultats.append(AffirmationJugee(a, False, "citation_invalide", None))
        else:
            resultats.append(AffirmationJugee(a, j.soutenue, "nli", j))
    return Attribution(resultats)
