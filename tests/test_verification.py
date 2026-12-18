import pytest

from src.generation.prompt import Source
from src.verification import attribution, nli
from src.verification.affirmations import decomposer
from src.verification.nli import Jugement, fenetres
from src.verification.temoins import CAS_TEMOINS

# --- découpage en affirmations ------------------------------------------------


def test_une_affirmation_par_phrase_avec_ses_citations():
    r = (
        "Non. La garantie ne peut excéder deux mois de loyer (art. 248) [bsard:648]. "
        "Elle est placée sur un compte bloqué [bsard:649]."
    )
    a = decomposer(r)
    assert [x.texte for x in a] == [
        "La garantie ne peut excéder deux mois de loyer (art. 248).",
        "Elle est placée sur un compte bloqué.",
    ]
    assert [x.citations for x in a] == [("bsard:648",), ("bsard:649",)]
    assert not any(x.herite for x in a)


def test_puces_et_markdown_retires_introduction_herite():
    r = (
        "L'état des lieux est financé par les parties :\n\n"
        "* **Entrée :** il est dressé à frais communs [bsard:2501, bsard:838].\n"
        "* **Sortie :** il est établi à frais partagés [bsard:838]."
    )
    a = decomposer(r)
    assert a[0].herite and a[0].citations == ("bsard:2501", "bsard:838")
    assert a[1].texte == "Entrée : il est dressé à frais communs."
    assert a[2].citations == ("bsard:838",)


def test_citation_apres_le_point_rattachee_a_la_phrase():
    a = decomposer("Le délai est de quinze jours. [bsard:1]")
    assert len(a) == 1 and a[0].citations == ("bsard:1",) and not a[0].herite


def test_arabe():
    a = decomposer(
        "نعم، يجوز الإبراء عن نفقة مستقبلية في حدود شهر [egylaw:30142b175cd5]."
    )
    assert len(a) == 1 and a[0].citations == ("egylaw:30142b175cd5",)


# --- fenêtres ---------------------------------------------------------------


class TokMots:
    """Tokenizer factice : un mot = un token."""

    def __call__(self, texte, add_special_tokens=False):
        return {"input_ids": texte.split()}


def test_fenetres_phrases_entieres_avec_chevauchement():
    premisse = " ".join(f"Phrase {i} de cinq mots." for i in range(10))
    fs = fenetres(premisse, "deux mots", TokMots(), max_tokens=4 + 2 + 32)
    assert len(fs) > 1
    assert all(len(f.split()) <= 32 for f in fs)
    for a, b in zip(fs, fs[1:], strict=False):  # la dernière phrase est reprise
        assert b.startswith(a.split(". ")[-1].rstrip("."))
    assert "Phrase 9" in fs[-1]


def test_fenetres_phrase_trop_longue_coupee_avec_chevauchement():
    """Texte sans ponctuation (cas des extraits arabes) : fenêtres qui se
    chevauchent de moitié, pour qu'une règle et son exception voisines se
    retrouvent dans une même fenêtre."""
    texte = " ".join(f"m{i}" for i in range(100))
    fs = fenetres(texte, "h", TokMots(), max_tokens=4 + 1 + 40)
    assert len(fs) >= 4 and all(len(f.split()) <= 40 for f in fs)
    for a, b in zip(fs, fs[1:], strict=False):
        assert set(a.split()) & set(b.split())  # chevauchement
    assert "m0" in fs[0] and "m99" in fs[-1]


# --- attribution, avec un juge factice ---------------------------------------


class JugeFactice:
    """Soutenue si l'affirmation (sans le point final) figure dans le passage."""

    def juger(self, cas):
        return [
            Jugement(h.rstrip(".") in p, 0.9 if h.rstrip(".") in p else 0.1, 0.0, p)
            for p, h in cas
        ]


SOURCES = {
    "bsard:1": Source("bsard:1", "Art. 1", "La garantie ne peut excéder deux mois"),
    "bsard:2": Source("bsard:2", "Art. 2", "Le bail est écrit"),
}


def test_faithfulness_part_des_affirmations_soutenues():
    r = (
        "La garantie ne peut excéder deux mois [bsard:1]. "
        "La garantie est versée en espèces [bsard:1]."
    )
    a = attribution.verifier(r, SOURCES, JugeFactice())
    assert [x.soutenue for x in a.affirmations] == [True, False]
    assert a.faithfulness == 0.5


def test_citation_hors_sources_non_soutenue_sans_appel_au_juge():
    a = attribution.verifier(
        "Le bail est écrit et signé [bsard:99].", SOURCES, JugeFactice()
    )
    assert a.affirmations[0].motif == "citation_invalide"
    assert a.faithfulness == 0.0


def test_reponse_sans_affirmation():
    assert (
        attribution.verifier("INFORMATION_ABSENTE", SOURCES, JugeFactice()).faithfulness
        is None
    )


# --- cas témoins, avec le vrai modèle ----------------------------------------


@pytest.mark.modele
@pytest.mark.parametrize("passage,affirmation,attendu,nature", CAS_TEMOINS)
def test_cas_temoins(passage, affirmation, attendu, nature):
    (j,) = nli.JugeNLI(cache_dir=None).juger([(passage, affirmation)])
    assert j.soutenue is attendu, f"{nature} : p_implication={j.p_implication:.3f}"


def test_preselection_garde_les_fenetres_les_plus_proches_dans_l_ordre():
    fs = ["chat noir dort", "loyer garantie deux mois", "pluie", "garantie locative"]
    assert nli.preselection(fs, "La garantie de deux mois de loyer", 2) == [
        "loyer garantie deux mois",
        "garantie locative",
    ]
    assert nli.preselection(fs, "x", None) == fs
