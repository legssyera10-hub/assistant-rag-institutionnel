import math

import pytest

from src.eval.jeu import QuestionEval
from src.eval.recherche import agreger, empreinte_jeu, evaluer


def q(qid, langue, docs, repondable=True):
    return QuestionEval(
        qid=qid,
        question="?",
        langue=langue,
        origine="test",
        type="factuelle" if repondable else "non_repondable",
        repondable=repondable,
        ancres=[{"doc_id": d} for d in docs],
        motif_non_repondable=None if repondable else "hors_corpus",
    )


def test_evaluer_et_agreger_par_langue():
    questions = [q("q1", "fr", ["a"]), q("q2", "fr", ["b"]), q("q3", "ar", ["c"])]
    classements = [["a", "x"], ["x", "y"], ["x", "c"]]
    df = evaluer(questions, classements)
    rangs = df.set_index("qid")["rang_premier"]
    assert (rangs["q1"], rangs["q3"]) == (1, 2)
    assert math.isnan(rangs["q2"])  # aucun pertinent trouvé dans la profondeur
    ag = agreger(df).set_index(["groupe", "metrique"])["moyenne"]
    assert ag["fr", "hit_1"] == pytest.approx(0.5)
    assert ag["ar", "mrr"] == pytest.approx(0.5)
    assert ag["tout", "hit_5"] == pytest.approx(2 / 3)


def test_non_repondable_exclue_des_moyennes():
    questions = [q("q1", "fr", ["a"]), q("q2", "fr", [], repondable=False)]
    df = evaluer(questions, [["a"], ["a"]])
    assert math.isnan(df.set_index("qid").loc["q2", "mrr"])
    ag = agreger(df).set_index(["groupe", "metrique"])
    assert ag.loc[("tout", "mrr"), "n"] == 1


def test_empreinte_depend_des_pertinents():
    a = [q("q1", "fr", ["a"])]
    assert empreinte_jeu(a) == empreinte_jeu([q("q1", "fr", ["a"])])
    assert empreinte_jeu(a) != empreinte_jeu([q("q1", "fr", ["b"])])
