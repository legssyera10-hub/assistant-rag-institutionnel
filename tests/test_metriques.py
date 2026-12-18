"""Métriques vérifiées sur des exemples jouets calculés à la main."""

import math

import pytest

from src.eval.metriques import (
    dedoublonner,
    hit_at_k,
    moyenne_ic,
    mrr,
    ndcg_at_k,
    recall_at_k,
)

PERTINENTS = {"a", "b"}
RESULTATS = ["x", "a", "y", "b", "z"]  # a au rang 2, b au rang 4


def test_hit_et_recall_different_sur_plusieurs_pertinents():
    assert hit_at_k(PERTINENTS, RESULTATS, 1) == 0.0
    assert hit_at_k(PERTINENTS, RESULTATS, 2) == 1.0
    assert recall_at_k(PERTINENTS, RESULTATS, 2) == 0.5  # a seulement
    assert recall_at_k(PERTINENTS, RESULTATS, 5) == 1.0


def test_mrr_premier_pertinent():
    assert mrr(PERTINENTS, RESULTATS) == 0.5
    assert mrr(PERTINENTS, ["x", "y"]) == 0.0


def test_ndcg_calcule_a_la_main():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # rangs 2 et 4
    ideal = 1 / math.log2(2) + 1 / math.log2(3)  # rangs 1 et 2
    assert ndcg_at_k(PERTINENTS, RESULTATS, 5) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(PERTINENTS, ["a", "b"], 5) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metrique",
    [
        lambda p, r: hit_at_k(p, r, 5),
        lambda p, r: recall_at_k(p, r, 5),
        mrr,
        lambda p, r: ndcg_at_k(p, r, 5),
    ],
)
def test_non_repondable_donne_nan_jamais_zero(metrique):
    assert math.isnan(metrique(set(), RESULTATS))


def test_moyenne_ignore_les_nan():
    moy, bas, haut, n = moyenne_ic([1.0, 0.0, float("nan"), 1.0])
    assert (moy, n) == (pytest.approx(2 / 3), 3)
    assert bas <= moy <= haut


def test_dedoublonner_garde_le_meilleur_rang():
    assert dedoublonner(["d1", "d2", "d1", "d3", "d2"]) == ["d1", "d2", "d3"]


def test_diff_appariee_detecte_un_ecart_constant():
    import numpy as np

    from src.eval.comparer import diff_appariee

    a = np.array([0.0, 0.5, 1.0, 0.2] * 25)
    ecart, bas, haut, n = diff_appariee(a, a + 0.1)
    assert (round(ecart, 6), n) == (0.1, 100)
    assert bas > 0  # écart constant : établi, intervalle serré
    ecart, bas, haut, _ = diff_appariee(a, a)
    assert ecart == 0 and bas <= 0 <= haut


def test_diff_appariee_ignore_les_nan():
    import numpy as np

    from src.eval.comparer import diff_appariee

    nan = float("nan")
    *_, n = diff_appariee(np.array([1.0, nan, 0.0]), np.array([1.0, 1.0, nan]))
    assert n == 1
