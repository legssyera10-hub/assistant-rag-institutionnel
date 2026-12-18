"""Reranking par cross-encodeur : la question et le passage sont lus ENSEMBLE par le
modèle, qui juge directement leur pertinence (au lieu de comparer deux vecteurs
calculés séparément). Plus précis, beaucoup plus lent : on ne l'applique qu'aux
premiers candidats de la recherche hybride.

Modèle : mmarco-mMiniLMv2-L12-H384 (118 M de paramètres, ~470 Mo, multilingue dont
français et arabe), dans le budget mémoire du plan. bge-reranker-v2-m3 (568 M,
~2,3 Go) écarté pour la RAM de la machine (D-43, D-44).
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

from src.utils.cache import cached_batch

log = logging.getLogger(__name__)

MODELE = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


@lru_cache(maxsize=1)
def charger_modele():
    from sentence_transformers import CrossEncoder

    log.info("Chargement de %s @ %s", MODELE, REVISION[:8])
    return CrossEncoder(MODELE, revision=REVISION, device="cpu", max_length=512)


def _predire(paires: list[str], batch_size: int) -> list[float]:
    entrees = [json.loads(p) for p in paires]
    scores = charger_modele().predict(
        entrees, batch_size=batch_size, show_progress_bar=len(entrees) > 512
    )
    return [float(s) for s in scores]


def scorer(
    question: str,
    passages: list[str],
    *,
    cache_dir: Path | None,
    batch_size: int = 16,
) -> list[float]:
    """Score de pertinence de chaque passage pour la question (plus haut = mieux).
    Mis en cache par (modèle, question, passage) ; `cache_dir=None` désactive le
    cache, pour mesurer la vraie latence."""
    paires = [json.dumps([question, p], ensure_ascii=False) for p in passages]
    if cache_dir is None:
        return _predire(paires, batch_size)
    return cached_batch(
        f"rerank/{MODELE}@{REVISION[:12]}",
        paires,
        lambda manquants: _predire(manquants, batch_size),
        root=cache_dir,
    )
