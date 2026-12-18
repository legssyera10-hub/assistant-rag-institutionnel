import pytest

from src.ingestion.normalisation import normaliser, normaliser_ar, normaliser_fr


def test_fr_paragraphes_colles_accents_casse():
    t = "pourvu d'un représentant légal.B. § 1er. A sa requête"
    assert normaliser_fr(t) == "pourvu d'un representant legal. b. § 1er. a sa requete"


def test_fr_apostrophe_typographique_et_espaces():
    assert normaliser_fr("l’Etat   et\nla  Région") == "l'etat et la region"


def test_ar_configuration_par_defaut():
    # alef à hamza, diacritiques, tatweel, ya final, chiffres arabes
    t = "إِنَّ الْمادّـــة ١٢ فى القانون"
    assert normaliser_ar(t) == "ان المادة 12 في القانون"


def test_ar_ta_marbuta_seulement_sur_demande():
    assert normaliser_ar("المادة") == "المادة"
    assert normaliser_ar("المادة", fold_ta_marbuta=True) == "الماده"


def test_ar_texte_brut_si_tout_desactive():
    t = "أَنَّ فى"
    assert normaliser_ar(t, alef=False, diacritiques=False, fold_ya=False) == t


def test_langue_inconnue():
    with pytest.raises(ValueError):
        normaliser("text", "en")
