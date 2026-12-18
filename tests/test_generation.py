from src.generation.prompt import (
    MARQUEUR_ABSENCE,
    MAX_CARACTERES_SOURCE,
    Source,
    construire_prompt,
    contient_marqueur,
    est_abstention,
    extraire_citations,
    formater_source,
    ordonner_extremites,
)
from src.retrieval.pipeline import detecter_langue


def test_ordre_extremites():
    assert ordonner_extremites([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2]
    assert ordonner_extremites([1, 2, 3, 4]) == [1, 3, 4, 2]
    assert ordonner_extremites([1]) == [1]
    assert ordonner_extremites([]) == []


def test_extremites_garde_tous_les_elements():
    x = list(range(10))
    assert sorted(ordonner_extremites(x)) == x


def test_citations_formats_varies():
    r = (
        "Il faut 18 ans [bsard:1010]. Exception [bsard:1010, bsard:1011] ; voir "
        "[doc:egylaw:ab12] et [Doc: bsard:7]. Pas une citation : [note] [1]."
    )
    assert extraire_citations(r) == [
        "bsard:1010",
        "bsard:1011",
        "egylaw:ab12",
        "bsard:7",
    ]


def test_citations_absentes():
    assert extraire_citations("Aucune source.") == []


def test_abstention_stricte_et_ambigue():
    assert est_abstention(MARQUEUR_ABSENCE)
    assert est_abstention(f"  {MARQUEUR_ABSENCE}.\n")
    ambigu = f"{MARQUEUR_ABSENCE} — mais l'article 1 dit que… [bsard:1]"
    assert not est_abstention(ambigu)
    assert contient_marqueur(ambigu)
    assert not contient_marqueur("Réponse normale [bsard:1].")


def test_prompt_contient_sources_dans_l_ordre_recu():
    s = [Source("bsard:2", "Art. 2", "deux"), Source("bsard:1", "Art. 1", "un")]
    p = construire_prompt("Question ?", s)
    assert p.index("[bsard:2] Art. 2") < p.index("[bsard:1] Art. 1")
    assert MARQUEUR_ABSENCE in p and p.rstrip().endswith("Question : Question ?")


def test_source_longue_tronquee_et_titre_vide():
    s = Source("egylaw:ab", "", "x" * (MAX_CARACTERES_SOURCE + 50))
    texte = formater_source(s)
    assert texte.startswith("[egylaw:ab]\n")
    assert texte.endswith(" […]")
    assert len(texte) < MAX_CARACTERES_SOURCE + 30


def test_detecter_langue():
    assert detecter_langue("ما هي مدة حضانة الصغير؟") == "ar"
    assert detecter_langue("Quel est l'âge du mariage ?") == "fr"
    assert detecter_langue("Article 20 من القانون رقم 25 لسنة 1929") == "ar"
