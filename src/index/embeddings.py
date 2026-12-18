"""Embeddings multilingues e5, avec préfixes obligatoires et cache disque.

Piège E5 : le modèle a été entraîné avec « query: » devant les questions et
« passage: » devant les documents. Les oublier, ou mettre le même des deux côtés, ne
lève aucune erreur mais dégrade les scores. Les deux fonctions publiques sont les
SEULES à appeler le modèle, et un test vérifie le préfixe de chacune.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from src.utils.cache import cached_batch

log = logging.getLogger(__name__)

MODELE = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"  # commit figé du Hub
DIMENSION = 384
LIMITE_TOKENS = 512  # longueur maximale d'entrée d'e5, tokens spéciaux compris

PREFIXE_QUESTION = "query: "
PREFIXE_PASSAGE = "passage: "


@lru_cache(maxsize=1)
def charger_modele():
    """Chargé une seule fois, et seulement si un calcul est nécessaire : un run dont
    tous les vecteurs sont en cache ne charge pas le modèle (~470 Mo de RAM)."""
    from sentence_transformers import SentenceTransformer

    log.info("Chargement de %s @ %s", MODELE, REVISION[:8])
    return SentenceTransformer(MODELE, revision=REVISION, device="cpu")


def tokeniseur():
    """Tokeniseur d'e5 au format attendu par le découpage : positions des tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELE, revision=REVISION)
    # Les documents longs dépassent 512 tokens : c'est voulu, on compte pour découper
    tok.model_max_length = 10**9

    def positions(texte: str) -> list[tuple[int, int]]:
        enc = tok(texte, add_special_tokens=False, return_offsets_mapping=True)
        return [(d, f) for d, f in enc["offset_mapping"] if f > d]

    return positions


def _encoder(textes: list[str], batch_size: int) -> list[list[float]]:
    return (
        charger_modele()
        .encode(
            textes,
            batch_size=batch_size,  # petit : la machine n'a que 7,8 Go
            normalize_embeddings=True,  # unitaires : cosinus = produit scalaire
            show_progress_bar=len(textes) > 256,
            convert_to_numpy=True,
        )
        .tolist()
    )


def _namespace(role: str) -> str:
    return f"embed/{MODELE}@{REVISION[:12]}/{role}"


def embed_passages(
    textes: list[str], *, cache_dir: Path, batch_size: int = 16
) -> list[list[float]]:
    entrees = [PREFIXE_PASSAGE + t for t in textes]
    return cached_batch(
        _namespace("passage"),
        entrees,
        lambda manquants: _encoder(manquants, batch_size),
        root=cache_dir,
    )


def embed_questions(
    questions: list[str], *, cache_dir: Path, batch_size: int = 32
) -> list[list[float]]:
    entrees = [PREFIXE_QUESTION + q for q in questions]
    return cached_batch(
        _namespace("query"),
        entrees,
        lambda manquants: _encoder(manquants, batch_size),
        root=cache_dir,
    )


def embed_question(question: str, *, cache_dir: Path) -> list[float]:
    return embed_questions([question], cache_dir=cache_dir, batch_size=1)[0]
