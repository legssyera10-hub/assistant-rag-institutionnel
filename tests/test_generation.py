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


def _q(qid, repondable, langue):
    from src.eval.jeu import QuestionEval

    return QuestionEval(qid, "?", langue, "manuelle", "t", repondable)


def test_plan_tourniquet_et_ordres():
    from src.eval.generation import planifier

    qs = [_q(f"r{i}", True, "fr") for i in range(3)]
    qs += [_q(f"a{i}", True, "ar") for i in range(3)]
    qs += [_q(f"n{i}", False, "fr") for i in range(2)]
    ordres = ["decroissant", "extremites"]
    plan = planifier(qs, ordres, "extremites")
    assert len(plan) == 8
    # les quatre premières places : un de chaque groupe présent, dans l'ordre fixé
    assert [(q.repondable, q.langue) for q, _ in plan[:3]] == [
        (True, "fr"),
        (True, "ar"),
        (False, "fr"),
    ]
    for q, o in plan:
        assert o == (ordres if q.repondable else ["extremites"])
    assert [q.qid for q, _ in plan] == [
        q.qid for q, _ in planifier(qs[::-1], ordres, "extremites")
    ]


def test_hors_ligne_n_appelle_jamais_l_api(tmp_path, monkeypatch):
    import pytest

    from src.generation.llm import ClientLLM, PasEnCache

    monkeypatch.setenv("GEMINI_API_KEY", "factice")
    llm = ClientLLM(cache_dir=tmp_path, hors_ligne=True)

    def interdit(*a, **k):
        raise AssertionError("appel à l'API en mode hors ligne")

    monkeypatch.setattr(llm, "_appeler", interdit)
    with pytest.raises(PasEnCache):
        llm.generer("question jamais posée")


def _client_qui_echoue(monkeypatch, tmp_path, erreur):
    """ClientLLM dont l'API renvoie toujours `erreur`, sans attente réelle."""
    from src.generation import llm as module

    monkeypatch.setenv("GEMINI_API_KEY", "factice")
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    client = module.ClientLLM(cache_dir=tmp_path, max_tentatives=3)
    appels = []

    class Modeles:
        def generate_content(self, **k):
            appels.append(1)
            raise erreur

    client._client = type("Faux", (), {"models": Modeles()})()
    return client, appels


def test_surcharge_persistante_arret_propre(tmp_path, monkeypatch):
    import pytest
    from google.genai import errors

    from src.generation.llm import LLMIndisponible, ServiceSurcharge

    e = errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})
    client, appels = _client_qui_echoue(monkeypatch, tmp_path, e)
    with pytest.raises(ServiceSurcharge) as exc:
        client.generer("question")
    assert isinstance(exc.value, LLMIndisponible)
    assert len(appels) == 3  # tous les essais ont été faits avant d'abandonner
    assert not list(tmp_path.rglob("*.json"))  # rien d'écrit dans le cache


def test_erreur_client_non_retentee(tmp_path, monkeypatch):
    import pytest
    from google.genai import errors

    e = errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT"}})
    client, appels = _client_qui_echoue(monkeypatch, tmp_path, e)
    with pytest.raises(errors.ClientError):
        client.generer("question")
    assert len(appels) == 1


def test_parcourir_distingue_quota_et_surcharge():
    """--patienter réessaie après une surcharge, jamais après le quota du jour."""
    from types import SimpleNamespace

    from src.eval.generation import parcourir
    from src.generation.llm import QuotaEpuise, ServiceSurcharge

    plan = [
        (SimpleNamespace(qid=f"q{i}", question="?", langue="fr"), ["a", "b"])
        for i in range(3)
    ]
    recherche = SimpleNamespace(classer=lambda q, langue: [])

    for erreur, quota in [(ServiceSurcharge("503"), False), (QuotaEpuise("429"), True)]:

        class Echec:
            def __init__(self, e):
                self.e = e

            def repondre(self, *a, **k):
                raise self.e

        llm = SimpleNamespace(hors_ligne=False)
        p = parcourir(plan, recherche, {"a": Echec(erreur), "b": Echec(erreur)}, llm)
        assert p.quota is quota and p.arret
        assert p.manquants == 6 and not p.lignes
        assert llm.hors_ligne  # plus aucun appel pendant le reste du parcours
