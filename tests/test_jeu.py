import json

import pytest

from src.eval.jeu import QuestionEval, charger_jeu, valider


def ecrire(path, lignes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lignes),
        encoding="utf-8",
    )


def source(qid, statut="repondable", ancres=({"doc_id": "bsard:1"},)):
    return {
        "qid": qid,
        "source": "bsard",
        "langue": "fr",
        "question": f"question {qid} ?",
        "statut": statut,
        "ancres": list(ancres),
        "reponse_ref": None,
        "meta": {},
    }


@pytest.fixture
def dossiers(tmp_path):
    extracted, eval_dir = tmp_path / "extracted", tmp_path / "eval"
    ecrire(
        extracted / "questions_source.jsonl",
        [
            source("bsard:1"),
            source("bsard:2", ancres=({"doc_id": "bsard:1"}, {"doc_id": "bsard:2"})),
            source("bsard:3", statut="hors_corpus_candidat", ancres=()),
            source("bsard:4", statut="hors_corpus_candidat", ancres=()),
            source("bsard:5", statut="hors_corpus_candidat", ancres=()),
        ],
    )
    ecrire(
        eval_dir / "validation_hors_corpus.jsonl",
        [
            {"qid": "bsard:3", "verdict": "non_repondable", "note": ""},
            {"qid": "bsard:4", "verdict": "repondable_en_partie", "note": "art. 5"},
        ],
    )
    ecrire(
        eval_dir / "questions_manuelles.jsonl",
        [
            {
                "qid": "m001",
                "question": "Quel est le délai de recours pour un bail commercial ?",
                "langue": "fr",
                "type": "non_repondable",
                "repondable": False,
                "motif_non_repondable": "piege",
                "auteur": "humain",
            }
        ],
    )
    return extracted, eval_dir


def test_assemblage_des_trois_origines(dossiers):
    jeu = {q.qid: q for q in charger_jeu(*dossiers)}
    assert jeu["bsard:1"].type == "factuelle"
    assert jeu["bsard:2"].type == "multi_passages"
    assert jeu["bsard:2"].docs_pertinents == {"bsard:1", "bsard:2"}
    assert jeu["bsard:3"].motif_non_repondable == "hors_corpus"  # validée
    assert "bsard:4" not in jeu  # rejetée : le corpus y répond en partie
    assert "bsard:5" not in jeu  # pas encore validée
    assert jeu["m001"].origine == "manuelle"


def test_split_stable_quand_on_ajoute_des_questions(dossiers):
    avant = {q.qid: q.split for q in charger_jeu(*dossiers)}
    extracted, eval_dir = dossiers
    with (eval_dir / "questions_manuelles.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "qid": "m002",
                    "question": "Quel temps fera-t-il demain ?",
                    "langue": "fr",
                    "type": "non_repondable",
                    "repondable": False,
                    "motif_non_repondable": "hors_perimetre",
                    "auteur": "humain",
                }
            )
            + "\n"
        )
    apres = {q.qid: q.split for q in charger_jeu(*dossiers)}
    assert all(apres[qid] == split for qid, split in avant.items())


@pytest.mark.parametrize(
    "champs, message",
    [
        ({"repondable": True, "ancres": []}, "sans ancre"),
        (
            {
                "repondable": False,
                "motif_non_repondable": "flou",
                "type": "non_repondable",
            },
            "motif invalide",
        ),
        (
            {
                "repondable": False,
                "ancres": [{"doc_id": "x"}],
                "type": "non_repondable",
                "motif_non_repondable": "piege",
            },
            "avec des ancres",
        ),
        ({"type": "inconnu", "ancres": [{"doc_id": "x"}]}, "type inconnu"),
        ({"auteur": None, "ancres": [{"doc_id": "x"}]}, "sans auteur humain"),
    ],
)
def test_validation_des_annotations(champs, message):
    base = {
        "qid": "q",
        "question": "?",
        "langue": "fr",
        "origine": "manuelle",
        "type": "factuelle",
        "repondable": True,
        "auteur": "humain",
    }
    with pytest.raises(ValueError, match=message):
        valider(QuestionEval(**{**base, **champs}))


def test_ancres_etendues_aux_extraits_identiques():
    from src.eval.jeu import etendre_ancres

    reponse = "ينتهي حق حضانة النساء ببلوغ الصغير سن العاشرة"
    docs = [
        {"doc_id": "ar:1", "langue": "ar", "texte": f"مقدمة {reponse} خاتمة"},
        {"doc_id": "ar:2", "langue": "ar", "texte": f"نص آخر {reponse}"},  # doublon
        {"doc_id": "ar:3", "langue": "ar", "texte": "لا يلزم ذلك"},
    ]
    longue = QuestionEval(
        qid="q1",
        question="?",
        langue="ar",
        origine="egylaw",
        type="factuelle",
        repondable=True,
        ancres=[{"doc_id": "ar:1", "extrait": reponse}],
    )
    courte = QuestionEval(
        qid="q2",
        question="?",
        langue="ar",
        origine="egylaw",
        type="factuelle",
        repondable=True,
        ancres=[{"doc_id": "ar:1", "extrait": "لا يلزم"}],
    )
    q1, q2 = etendre_ancres([longue, courte], docs)
    assert q1.docs_pertinents == {"ar:1", "ar:2"}
    assert q2.docs_pertinents == {"ar:1"}  # réponse trop courte : pas d'extension
