import re

from src.index.decoupage import ConfigDecoupage, decouper, passage_id


def par_espaces(texte):
    """Tokeniseur de test : un token par mot."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", texte)]


CONFIG = ConfigDecoupage(nom="t", cible=8, max_tokens=10, recouvrement=0.2)


def test_document_court_un_seul_passage():
    (p,) = decouper("d1", "  Le délai est de quinze jours.  ", par_espaces, CONFIG)
    assert p.texte == "Le délai est de quinze jours."
    assert (p.ordre, p.n_tokens) == (0, 6)


def test_document_long_coupe_aux_paragraphes():
    texte = (
        "§ 1er. Le bailleur doit remettre le bien en bon état. "
        "§ 2. Le preneur doit user du bien en bon père de famille. "
        "§ 3. Le bail prend fin à son terme."
    )
    # Paragraphes de 11, 13 et 9 tokens : chacun tient sous 14, deux ensemble non
    config = ConfigDecoupage(nom="t", cible=12, max_tokens=14)
    passages = decouper("d1", texte, par_espaces, config)
    assert [p.texte[:4] for p in passages] == ["§ 1e", "§ 2.", "§ 3."]
    for p in passages:
        assert texte[p.char_debut : p.char_fin] == p.texte  # extrait exact
        assert p.n_tokens <= config.max_tokens


def test_coupe_forcee_avec_recouvrement_et_couverture_complete():
    mots = [f"m{i}" for i in range(25)]  # aucune ponctuation : coupe forcée
    texte = " ".join(mots)
    passages = decouper("d1", texte, par_espaces, CONFIG)
    assert all(p.n_tokens <= 10 for p in passages)
    couverts = set()
    for p in passages:
        couverts |= set(p.texte.split())
    assert couverts == set(mots)  # rien n'est perdu
    # recouvrement de 20 % de 10 tokens = 2 mots communs entre morceaux successifs
    communs = set(passages[0].texte.split()) & set(passages[1].texte.split())
    assert communs == {"m8", "m9"}


def test_plafond_abaisse_par_l_appelant():
    texte = " ".join(["mot"] * 9)
    assert len(decouper("d1", texte, par_espaces, CONFIG)) == 1
    assert len(decouper("d1", texte, par_espaces, CONFIG, max_tokens=5)) == 2


def test_identifiant_stable_et_propre_a_la_configuration():
    assert passage_id("a", "d1", 0) == passage_id("a", "d1", 0)
    assert passage_id("a", "d1", 0) != passage_id("b", "d1", 0)
