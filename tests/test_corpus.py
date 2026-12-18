import pandas as pd
import pytest

from src.ingestion.corpus import charger_bsard, ecrire_immuable, localiser


def test_localiser_exact():
    assert localiser("quinze jours", "Le délai est de quinze jours.") == (16, 28)


def test_localiser_apres_normalisation_alef_et_espaces():
    contexte = "يجوز  للزوجة   أن تطلب الطلاق"
    extrait = "للزوجة ان تطلب"  # alef sans hamza, espaces simples
    debut, fin = localiser(extrait, contexte)
    # L'extrait renvoyé est celui du texte original, hamza et espaces compris
    assert contexte[debut:fin] == "للزوجة   أن تطلب"


def test_localiser_absent():
    assert localiser("trente jours", "Le délai est de quinze jours.") is None


def test_ecriture_immuable(tmp_path):
    p = tmp_path / "docs.jsonl"
    sha = ecrire_immuable(p, "a\n")
    assert ecrire_immuable(p, "a\n") == sha  # même contenu : accepté
    with pytest.raises(RuntimeError, match="contenu différent"):
        ecrire_immuable(p, "b\n")
    assert p.read_text(encoding="utf-8") == "a\n"  # rien n'a été écrasé


@pytest.fixture
def bsard_jouet(tmp_path):
    d = tmp_path / "bsard"
    d.mkdir()
    pd.DataFrame(
        {
            "id": [1, 2, 3],
            "reference": ["Art. 1, Code A", "Art. 2, Code A", "Art. 1, Code B"],
            "article": ["texte 1", "texte 2", "texte 3"],
            "code": ["Code A", "Code A", "Code B"],
            "description": ["Titre I", None, "Titre II"],
        }
    ).to_csv(d / "articles.csv", index=False)
    colonnes = ["id", "category", "subcategory", "question", "article_ids"]
    pd.DataFrame(
        [
            [10, "c", "s", "Q dans A ?", "1,2"],
            [11, "c", "s", "Q hors corpus ?", "3"],
            [12, "c", "s", "Q mixte ?", "1,3"],
            [13, "c", "s", "Q  dans A ?", "2"],  # doublon de 10 (espaces)
        ],
        columns=colonnes,
    ).to_csv(d / "questions_train.csv", index=False)
    pd.DataFrame(columns=colonnes).to_csv(d / "questions_test.csv", index=False)
    return tmp_path


def test_bsard_sous_ensemble_et_statuts(bsard_jouet):
    docs, questions, stats = charger_bsard(bsard_jouet, codes=("Code A",))
    assert [d.doc_id for d in docs] == ["bsard:1", "bsard:2"]
    par_qid = {q.qid: q for q in questions}
    assert par_qid["bsard:10"].statut == "repondable"
    assert par_qid["bsard:10"].meta["ids_source"] == [10, 13]  # doublon fusionné
    assert par_qid["bsard:11"].statut == "hors_corpus_candidat"
    assert par_qid["bsard:11"].ancres == []
    assert "bsard:12" not in par_qid  # mixte : écartée
    assert stats == {
        "doublons_fusionnes": 1,
        "repondable": 1,
        "hors_corpus_candidat": 1,
        "mixtes_ecartees": 1,
    }
