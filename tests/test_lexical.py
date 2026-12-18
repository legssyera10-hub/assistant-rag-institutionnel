import pytest

from src.retrieval.hybride import rrf
from src.retrieval.lexical import IndexBM25, tokeniser


def test_tokeniser_meme_traitement_question_et_passage():
    # La normalisation s'applique des deux côtés : « فى » (ya sans points) == « في »
    assert tokeniser("فى المحكمة", "ar", "B") == tokeniser("في المحكمة", "ar", "B")
    assert tokeniser("فى", "ar", "A") != tokeniser("في", "ar", "A")


def test_configurations_arabes():
    mot = "والمطلقة"
    assert tokeniser(mot, "ar", "C") == ["والمطلقه"]  # ة → ه
    assert tokeniser(mot, "ar", "D") == ["مطلقة"]  # préfixes retirés
    assert tokeniser(mot, "ar", "E") == ["طلق"]  # racine


def test_francais_insensible_a_la_config_morpho():
    t = "Le délai de préavis"
    assert {tuple(tokeniser(t, "fr", m)) for m in "ABCDE"} == {
        ("le", "delai", "de", "preavis")
    }


def test_bm25_classe_le_passage_pertinent_en_premier():
    passages = [
        {
            "passage_id": "p1",
            "doc_id": "d1",
            "langue": "fr",
            "texte": "Le bail de résidence principale",
        },
        {
            "passage_id": "p2",
            "doc_id": "d2",
            "langue": "fr",
            "texte": "Nul ne peut contracter mariage avant dix-huit ans",
        },
        {
            "passage_id": "p3",
            "doc_id": "d3",
            "langue": "fr",
            "texte": "Le vol est puni",
        },
    ]
    res = IndexBM25(passages).rechercher("âge du mariage : dix-huit ans ?", "fr")
    assert res[0]["doc_id"] == "d2"
    assert all(r["score"] > 0 for r in res)  # aucun passage sans mot commun


def test_configuration_inconnue():
    with pytest.raises(ValueError):
        IndexBM25([], morpho="Z")


def test_rrf_calcul_a_la_main():
    # a : 1/61 + 1/62 ; b : 1/62 + 1/61 ; c : 1/63 ; d : 1/61
    assert rrf([["a", "b", "c"], ["d", "a", "b"]])[:2] == ["a", "b"]
    classement = rrf([["a", "b", "c"], ["d", "a", "b"]])
    assert set(classement) == {"a", "b", "c", "d"}
    assert classement.index("d") < classement.index("c")
