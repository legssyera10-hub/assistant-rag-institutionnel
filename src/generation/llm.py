"""Appel au LLM (Gemini, offre gratuite de Google AI Studio).

Trois protections, parce que le quota gratuit est petit et que les runs
d'évaluation répètent les mêmes appels :
- cache disque par (modèle, prompt, paramètres) : relancer une évaluation ne
  consomme aucun quota pour les appels déjà faits, et un run interrompu reprend où
  il s'était arrêté ;
- intervalle minimal entre deux appels réels (limite de requêtes par minute) ;
- nouvelles tentatives avec attente croissante sur 429 (quota) et 5xx (serveur
  surchargé). Les autres erreurs remontent tout de suite.

Les échecs ne sont jamais mis en cache. La clé est lue dans l'environnement
(`.env`), jamais journalisée.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from src.utils.cache import cache_path, cached

log = logging.getLogger(__name__)

MODELE_LLM = "gemini-3.5-flash"  # D-45
# Niveau de réflexion interne de Gemini, fixé plutôt que laissé au défaut de l'API
# (qui peut changer) : la latence vient surtout de la file d'attente de l'offre
# gratuite, pas de la réflexion (« minimal » mesuré à 66 s, « low » à 32 s, D-45).
NIVEAU_REFLEXION = "low"
CODES_A_RETENTER = {429, 500, 502, 503, 504}
ATTENTE_MAX_S = 120.0  # au-delà, c'est un quota journalier : inutile d'attendre


class PasEnCache(LookupError):
    """Mode hors ligne : la réponse n'est pas en cache et aucun appel n'est permis."""


class LLMIndisponible(RuntimeError):
    """Gemini ne peut pas répondre pour l'instant : le run s'arrête proprement ;
    les réponses déjà obtenues sont en cache et la relance reprend où il s'était
    arrêté."""


class QuotaEpuise(LLMIndisponible):
    """Quota journalier atteint : relancer le lendemain."""


class ServiceSurcharge(LLMIndisponible):
    """Erreur serveur (503 « high demand »…) persistante malgré les nouveaux
    essais : saturation passagère côté Google, relancer plus tard."""


@dataclass(frozen=True)
class SortieLLM:
    texte: str
    fin: str  # raison d'arrêt rapportée par l'API (STOP, MAX_TOKENS, SAFETY…)
    tokens_entree: int | None
    tokens_sortie: int | None
    latence_s: float  # 0 si la réponse vient du cache
    depuis_cache: bool


def _delai_conseille(erreur: Exception) -> float | None:
    """L'API indique parfois l'attente à respecter (« retryDelay »: « 17s »)."""
    m = re.search(r"retryDelay['\"]?:\s*['\"](\d+(?:\.\d+)?)s", str(erreur))
    return float(m.group(1)) if m else None


class ClientLLM:
    def __init__(
        self,
        modele: str = MODELE_LLM,
        *,
        cache_dir: Path | None,
        intervalle_min_s: float = 4.0,
        niveau_reflexion: str = NIVEAU_REFLEXION,
        max_tentatives: int = 6,
        hors_ligne: bool = False,
    ):
        """`hors_ligne=True` : relit le cache sans jamais appeler l'API (état d'une
        évaluation étalée sur plusieurs jours, sans consommer de quota)."""
        from dotenv import load_dotenv
        from google import genai

        load_dotenv()
        cle = os.environ.get("GEMINI_API_KEY")
        if not cle:
            raise RuntimeError("GEMINI_API_KEY absente de l'environnement (.env)")
        self._client = genai.Client(api_key=cle)
        self.modele = modele
        self.niveau_reflexion = niveau_reflexion
        self.cache_dir = cache_dir
        self.intervalle_min_s = intervalle_min_s
        self.max_tentatives = max_tentatives
        self.hors_ligne = hors_ligne
        self._dernier_appel = 0.0

    def _attendre_creneau(self) -> None:
        reste = self._dernier_appel + self.intervalle_min_s - time.monotonic()
        if reste > 0:
            time.sleep(reste)
        self._dernier_appel = time.monotonic()

    def _appeler(self, prompt: str, temperature: float, max_tokens: int) -> dict:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=self.niveau_reflexion),
        )
        for tentative in range(1, self.max_tentatives + 1):
            self._attendre_creneau()
            t0 = time.perf_counter()
            try:
                r = self._client.models.generate_content(
                    model=self.modele, contents=prompt, config=config
                )
            except errors.APIError as e:
                if e.code not in CODES_A_RETENTER:
                    raise
                conseil = _delai_conseille(e)
                if e.code == 429 and (
                    "PerDay" in str(e) or (conseil or 0) > ATTENTE_MAX_S
                ):
                    raise QuotaEpuise(
                        f"Quota journalier de {self.modele} atteint "
                        f"(réouverture dans ~{(conseil or 0) / 3600:.1f} h)"
                    ) from e
                if tentative == self.max_tentatives:
                    raise ServiceSurcharge(
                        f"{self.modele} indisponible (erreur {e.code} après "
                        f"{tentative} essais) : relancer plus tard"
                    ) from e
                attente = conseil or min(60.0, 5.0 * 2 ** (tentative - 1))
                log.warning(
                    "Gemini %s (tentative %s/%s), nouvel essai dans %.0f s",
                    e.code,
                    tentative,
                    self.max_tentatives,
                    attente,
                )
                time.sleep(attente)
                continue
            latence = time.perf_counter() - t0
            candidat = r.candidates[0] if r.candidates else None
            usage = r.usage_metadata
            return {
                "texte": r.text or "",
                "fin": (
                    str(candidat.finish_reason.name)
                    if candidat and candidat.finish_reason
                    else "INCONNU"
                ),
                "tokens_entree": usage.prompt_token_count if usage else None,
                "tokens_sortie": usage.candidates_token_count if usage else None,
                "latence_s": round(latence, 3),
            }
        raise AssertionError("inatteignable")

    def generer(
        self, prompt: str, *, temperature: float = 0.0, max_tokens: int = 1024
    ) -> SortieLLM:
        """Température 0 : les runs d'évaluation doivent être reproductibles autant
        que l'API le permet (Gemini n'est pas parfaitement déterministe même à 0 ; le
        cache fige la première réponse obtenue)."""
        if self.cache_dir is None:
            if self.hors_ligne:
                raise PasEnCache("cache désactivé")
            return SortieLLM(
                **self._appeler(prompt, temperature, max_tokens), depuis_cache=False
            )
        namespace, payload = self._cle(prompt, temperature, max_tokens)
        deja = cache_path(self.cache_dir, namespace, payload).exists()
        if not deja and self.hors_ligne:
            raise PasEnCache(prompt[:80])
        v = cached(
            namespace,
            payload,
            lambda: self._appeler(prompt, temperature, max_tokens),
            root=self.cache_dir,
        )
        if deja:
            v = {**v, "latence_s": 0.0}
        return SortieLLM(**v, depuis_cache=deja)

    def _cle(self, prompt: str, temperature: float, max_tokens: int) -> tuple[str, str]:
        namespace = f"llm/{self.modele}"
        payload = json.dumps(
            {
                "prompt": prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reflexion": self.niveau_reflexion,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return namespace, payload
