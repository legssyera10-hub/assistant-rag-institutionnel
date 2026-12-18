import math

import numpy as np
import pandas as pd
import pytest

from src.abstention import calibration as cal
from src.abstention.signaux import reponse_possible, signaux
from src.retrieval.pipeline import Resultat


def test_ece_nulle_si_parfaitement_calibre():
    # tranche 0,2 : 1 réussite sur 5 ; tranche 0,8 : 4 sur 5
    p = [0.2] * 5 + [0.8] * 5
    y = [1, 0, 0, 0, 0] + [1, 1, 1, 1, 0]
    assert cal.ece(p, y) == pytest.approx(0.0)


def test_ece_surconfiance():
    # annonce 0,9 partout, réussit une fois sur deux : écart 0,4
    assert cal.ece([0.9] * 4, [1, 0, 1, 0]) == pytest.approx(0.4)


def test_ece_compte_les_probabilites_nulles():
    # le plan excluait p = 0 (« > lo ») : ici l'erreur doit être vue
    assert cal.ece([0.0, 0.0], [1, 1]) == pytest.approx(1.0)


def test_brier():
    assert cal.brier([1, 0], [1, 0]) == 0
    assert cal.brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)


def test_risque_couverture():
    c, r, s = cal.risque_couverture([0.9, 0.1, 0.5], [1, 0, 0])
    assert list(s) == [0.9, 0.5, 0.1]
    assert list(c) == pytest.approx([1 / 3, 2 / 3, 1])
    assert list(r) == pytest.approx([0, 0.5, 2 / 3])


def test_seuil_pour_risque_et_ex_aequo():
    p = [0.9, 0.8, 0.8, 0.3]
    y = [1, 1, 0, 0]
    # à risque 0 : seul 0,9 passe (les deux 0,8 ne se séparent pas)
    assert cal.seuil_pour_risque(p, y, 0.0) == 0.9
    # à risque 1/3 : 0,9 et les deux 0,8 ensemble (risque 1/3)
    assert cal.seuil_pour_risque(p, y, 0.34) == 0.8
    # impossible : tout refuser
    assert math.isinf(cal.seuil_pour_risque([0.5], [0], 0.1))


def test_calibrateurs_appris_entre_0_et_1():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "score_top1": rng.normal(size=200),
            "marge_top1_2": rng.normal(size=200),
            "moyenne_top3": rng.normal(size=200),
            "langue": rng.choice(["fr", "ar"], 200),
        }
    )
    y = (df.score_top1 + rng.normal(scale=0.5, size=200) > 0).astype(int)
    for nom, C in cal.CALIBRATEURS.items():
        p = C().fit(df, y).predict(df)
        assert ((p >= 0) & (p <= 1)).all(), nom
        assert cal.auroc(p, y) > 0.7, nom


def _r(doc, score):
    return Resultat(doc, doc + "#0", 0, score)


def test_signaux_et_cible():
    res = [_r("a", 3.0), _r("b", 1.0), _r("c", -1.0), _r("d", None)]
    s = signaux(res)
    assert s == {"score_top1": 3.0, "marge_top1_2": 2.0, "moyenne_top3": 1.0}
    assert reponse_possible(True, {"c"}, res, k=3)
    assert not reponse_possible(True, {"d"}, res, k=3)
    assert not reponse_possible(False, {"a"}, res, k=3)


def test_grille_quatre_cas():
    from src.eval.abstention import grille

    test = pd.DataFrame(
        {
            "repondable": [True, True, False, False],
            "gold_dans_sources": [True, False, False, False],
        }
    )
    g = grille(test, np.array([True, True, True, False]))
    assert g.loc["a_repondu", "repondable_source_trouvee"] == 1
    assert g.loc["a_repondu", "repondable_source_manquee"] == 1
    assert g.loc["a_repondu", "non_repondable"] == 1
    assert g.loc["s_est_abstenu", "non_repondable"] == 1


def test_seuil_non_repondables():
    p = [0.9, 0.7, 0.4, 0.1]
    # 0 % toléré : il faut passer au-dessus de la plus haute
    s = cal.seuil_pour_non_repondables(p, 0.0)
    assert s > 0.9 and (np.asarray(p) >= s).sum() == 0
    # 25 % de 4 = 1 tolérée : seule 0,9 passe
    s = cal.seuil_pour_non_repondables(p, 0.25)
    assert (np.asarray(p) >= s).sum() == 1
    # aucune non répondable : pas de contrainte
    assert math.isinf(cal.seuil_pour_non_repondables([], 0.1))
