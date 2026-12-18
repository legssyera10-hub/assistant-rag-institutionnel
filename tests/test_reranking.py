import pytest

from src.retrieval import reranking

pytestmark = pytest.mark.modele

QUESTION = "Quel est l'âge minimum pour se marier ?"
PASSAGES = [
    "Nul ne peut contracter mariage avant dix-huit ans révolus.",
    "La nationalité belge s'acquiert par déclaration auprès de l'officier.",
]


def test_passage_pertinent_mieux_classe():
    scores = reranking.scorer(QUESTION, PASSAGES, cache_dir=None)
    assert scores[0] > scores[1]


def test_cache_identique_au_calcul_direct(tmp_path):
    direct = reranking.scorer(QUESTION, PASSAGES, cache_dir=None)
    premier = reranking.scorer(QUESTION, PASSAGES, cache_dir=tmp_path)
    relu = reranking.scorer(QUESTION, PASSAGES, cache_dir=tmp_path)
    assert premier == pytest.approx(direct, abs=1e-5)
    assert relu == premier
