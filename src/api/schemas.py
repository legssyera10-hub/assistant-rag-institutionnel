"""Contrat de l'API : une réponse sourcée, ou une abstention motivée qui montre
quand même ce que la recherche a trouvé (un refus opaque est inutilisable)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    langue: Literal["fr", "ar"] | None = None  # détectée si absente


class Latences(BaseModel):
    recherche: int
    llm: int  # 0 si le LLM n'a pas été appelé
    total: int


class Source(BaseModel):
    doc_id: str
    titre: str
    extrait: str
    citee: bool  # citée dans la réponse, ou seulement fournie au LLM


class Repondu(BaseModel):
    statut: Literal["repondu"] = "repondu"
    langue: str
    reponse: str
    confiance: float  # probabilité calibrée de « réponse possible » (D-49, D-50)
    seuil: float
    sources: list[Source]
    faithfulness: float | None = None  # vérification d'attribution : jour 8
    latence_ms: Latences


Motif = Literal[
    "confiance_insuffisante",  # décidé avant le LLM : aucun appel
    "information_absente",  # le LLM a répondu INFORMATION_ABSENTE
    "citations_invalides",  # réponse sans source vérifiable
    "llm_indisponible",  # quota atteint ou service en panne
]


class Abstention(BaseModel):
    statut: Literal["abstention"] = "abstention"
    langue: str
    motif: Motif
    explication: str
    confiance: float
    seuil: float
    meilleurs_passages: list[Source]
    latence_ms: Latences


ReponseAPI = Annotated[Repondu | Abstention, Field(discriminator="statut")]
