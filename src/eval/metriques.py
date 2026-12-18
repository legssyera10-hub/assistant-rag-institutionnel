"""Métriques de recherche, au niveau du document (l'article = l'unité de citation).

Convention : sur une question non répondable (aucun document pertinent), toutes les
métriques de recherche valent `nan`. Il n'y a rien à retrouver : un 0 ferait baisser
la moyenne à tort, un 1 la gonflerait. Ces questions sont évaluées par l'abstention.

`hit@k` (au moins un document pertinent dans les k premiers) et `recall@k` (part des
documents pertinents retrouvés) diffèrent dès qu'une question a plusieurs documents
pertinents : 2 en médiane dans BSARD, jusqu'à 109.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

NAN = float("nan")


def dedoublonner(docs: Sequence[str]) -> list[str]:
    """Liste de documents classés, chacun à son meilleur rang (plusieurs passages
    d'un même article ne comptent qu'une fois)."""
    return list(dict.fromkeys(docs))


def hit_at_k(pertinents: set[str], resultats: Sequence[str], k: int) -> float:
    if not pertinents:
        return NAN
    return float(any(d in pertinents for d in resultats[:k]))


def recall_at_k(pertinents: set[str], resultats: Sequence[str], k: int) -> float:
    if not pertinents:
        return NAN
    return len(pertinents & set(resultats[:k])) / len(pertinents)


def mrr(pertinents: set[str], resultats: Sequence[str]) -> float:
    if not pertinents:
        return NAN
    for rang, d in enumerate(resultats, 1):
        if d in pertinents:
            return 1.0 / rang
    return 0.0


def ndcg_at_k(pertinents: set[str], resultats: Sequence[str], k: int) -> float:
    """nDCG à pertinence binaire."""
    if not pertinents:
        return NAN
    dcg = sum(
        1.0 / math.log2(rang + 1)
        for rang, d in enumerate(resultats[:k], 1)
        if d in pertinents
    )
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(pertinents), k) + 1))
    return dcg / ideal


def moyenne_ic(
    valeurs: Sequence[float], *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float, int]:
    """Moyenne (nan ignorés) et intervalle de confiance bootstrap percentile.

    Retourne (moyenne, borne basse, borne haute, n). Les intervalles sont rapportés
    partout : sur 40 questions arabes, un écart de 5 points peut n'être que du bruit.
    """
    v = np.asarray(valeurs, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return NAN, NAN, NAN, 0
    rng = np.random.default_rng(seed)
    tirages = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    bas, haut = np.quantile(tirages, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(bas), float(haut), int(v.size)
