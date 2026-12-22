"""Service et API avec des doublures : aucun modèle chargé, aucun appel à Gemini."""

import pytest
from fastapi.testclient import TestClient

from src.abstention.decision import Decideur
from src.api.service import Service
from src.generation.llm import QuotaEpuise, ServiceSurcharge
from src.generation.prompt import Source as SourceDoc
from src.generation.repondre import Reponse
from src.retrieval.pipeline import Resultat

DOCS = {
    f"bsard:{i}": SourceDoc(f"bsard:{i}", f"Art. {i}, Code Civil", "texte " * 200)
    for i in range(1, 8)
}


class FausseRecherche:
    def __init__(self, score_top1: float):
        self.score = score_top1

    def classer(self, question, langue, vecteur=None):
        scores = [self.score, -1.0, -2.0, -3.0, -4.0, -5.0, None]
        return [
            Resultat(f"bsard:{i}", f"bsard:{i}#0", i, s)
            for i, s in enumerate(scores, 1)
        ]


class FauxLLM:
    modele = "faux-llm"


class FauxAssistant:
    def __init__(self, texte="", erreur=None):
        self.sources, self.llm = DOCS, FauxLLM()
        self.texte, self.erreur, self.appels = texte, erreur, 0

    def repondre(self, question, langue, *, resultats):
        self.appels += 1
        if self.erreur:
            raise self.erreur
        from src.generation.prompt import (
            contient_marqueur,
            est_abstention,
            extraire_citations,
        )

        fournis = [r.doc_id for r in resultats[:5]]
        cit = extraire_citations(self.texte)
        return Reponse(
            question=question,
            langue=langue,
            texte=self.texte,
            abstention=est_abstention(self.texte),
            marqueur_present=contient_marqueur(self.texte),
            citations=cit,
            citations_hors_sources=[c for c in cit if c not in fournis],
            sources=fournis,
            resultats=resultats,
            latence_llm_s=1.5,
            tokens_entree=900,
            tokens_sortie=40,
        )


# confiance = sigmoïde(score_top1) ; seuil 0,5 dans les deux langues
DECIDEUR = Decideur(
    moyennes=[0, 0, 0, 0],
    echelles=[1, 1, 1, 1],
    coefficients=[1, 0, 0, 0],
    intercept=0.0,
    seuils={"fr": 0.5, "ar": 0.5},
    meta={},
)


def service(score, assistant):
    traces = []
    s = Service(FausseRecherche(score), assistant, DECIDEUR, journal=traces.append)
    return s, traces


def test_confiance_basse_abstention_sans_appel_llm():
    a = FauxAssistant("ne doit pas servir [bsard:1]")
    s, traces = service(-3.0, a)
    r = s.demander("Quel est l'âge du mariage ?")
    assert r.statut == "abstention" and r.motif == "confiance_insuffisante"
    assert a.appels == 0
    assert len(r.meilleurs_passages) == 5  # le refus montre ce qui a été trouvé
    assert r.meilleurs_passages[0].extrait.endswith("[…]")
    assert traces[0]["llm_appele"] is False and traces[0]["statut"] == "abstention"


def test_reponse_sourcee():
    a = FauxAssistant("Dix-huit ans [bsard:1].")
    s, traces = service(3.0, a)
    r = s.demander("Quel est l'âge du mariage ?")
    assert r.statut == "repondu"
    assert r.reponse == "Dix-huit ans [bsard:1]."
    assert [x.citee for x in r.sources] == [True, False, False, False, False]
    assert r.confiance > r.seuil
    t = traces[0]
    assert (
        t["llm_appele"] and t["tokens_entree"] == 900 and t["citations"] == ["bsard:1"]
    )


def test_llm_information_absente():
    s, _ = service(3.0, FauxAssistant("INFORMATION_ABSENTE"))
    r = s.demander("Question hors corpus ?")
    assert r.statut == "abstention" and r.motif == "information_absente"
    assert r.latence_ms.llm == 1500


def test_citation_inventee_non_affichee():
    s, _ = service(3.0, FauxAssistant("Réponse [bsard:999]."))
    r = s.demander("Question ?")
    assert r.statut == "abstention" and r.motif == "citations_invalides"


def test_reponse_sans_citation_non_affichee():
    s, _ = service(3.0, FauxAssistant("Réponse sans source."))
    assert s.demander("Question ?").motif == "citations_invalides"


def test_quota_atteint_abstention_technique():
    s, _ = service(3.0, FauxAssistant(erreur=QuotaEpuise("quota")))
    r = s.demander("Question ?")
    assert r.statut == "abstention" and r.motif == "llm_indisponible"
    assert len(r.meilleurs_passages) == 5


class JugeFixe:
    def __init__(self, soutenue=True, erreur=None):
        self.soutenue, self.erreur = soutenue, erreur

    def juger(self, cas):
        from src.verification.nli import Jugement

        if self.erreur:
            raise self.erreur
        return [Jugement(self.soutenue, 0.9, 0.0, p) for p, _ in cas]


def test_faithfulness_renvoyee_et_journalisee():
    a = FauxAssistant(
        "L'âge est de dix-huit ans [bsard:1]. Le mariage est civil [bsard:2]."
    )
    traces = []
    s = Service(
        FausseRecherche(3.0), a, DECIDEUR, journal=traces.append, juge=JugeFixe(False)
    )
    r = s.demander("Quel est l'âge du mariage ?")
    assert r.statut == "repondu" and r.faithfulness == 0.0
    assert traces[0]["faithfulness"] == 0.0


def test_panne_du_verificateur_ne_bloque_pas_la_reponse():
    a = FauxAssistant("L'âge est de dix-huit ans [bsard:1].")
    juge = JugeFixe(erreur=RuntimeError("modèle absent"))
    s = Service(FausseRecherche(3.0), a, DECIDEUR, juge=juge)
    r = s.demander("Quel est l'âge du mariage ?")
    assert r.statut == "repondu" and r.faithfulness is None


def test_seuil_infini_toujours_abstention():
    d = Decideur([0] * 4, [1] * 4, [1, 0, 0, 0], 0.0, {"fr": float("inf")}, {})
    s = Service(FausseRecherche(50.0), FauxAssistant("x [bsard:1]"), d)
    assert s.demander("Question ?").motif == "confiance_insuffisante"


@pytest.fixture
def client():
    from src.api.app import app, get_service

    s, _ = service(3.0, FauxAssistant("Dix-huit ans [bsard:1]."))
    app.dependency_overrides[get_service] = lambda: s
    yield TestClient(app)  # sans « with » : le démarrage réel n'est pas lancé
    app.dependency_overrides.clear()


def test_api_ask(client):
    r = client.post("/ask", json={"question": "Quel est l'âge du mariage ?"})
    assert r.status_code == 200
    corps = r.json()
    assert corps["statut"] == "repondu" and corps["langue"] == "fr"
    assert corps["sources"][0]["citee"] is True
    assert set(corps["latence_ms"]) == {"recherche", "llm", "total"}


def test_api_valide_l_entree(client):
    assert client.post("/ask", json={"question": "?"}).status_code == 422
    r = client.post("/ask", json={"question": "Question ?", "langue": "en"})
    assert r.status_code == 422


def test_api_documents(client):
    assert client.get("/documents/bsard:1").json()["titre"] == "Art. 1, Code Civil"
    assert client.get("/documents/inconnu").status_code == 404


@pytest.mark.integration
def test_ops_requetes(db):
    from src.api import ops

    with db.transaction(force_rollback=True):  # rien ne reste dans la base
        ops.creer_schema(db)
        id_ = ops.inserer(
            db,
            {
                "question": "Quel est l'âge du mariage ?",
                "langue": "fr",
                "statut": "repondu",
                "confiance": 0.93,
                "llm_appele": True,
                "sources": ["bsard:1"],
                "citations": ["bsard:1"],
            },
        )
        statut, sources = db.execute(
            "SELECT statut, sources FROM ops.requetes WHERE id = %s", (id_,)
        ).fetchone()
        assert statut == "repondu" and sources == ["bsard:1"]


def test_interface_web_servie(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert '<script src="/static/app.js">' in r.text
    js = client.get("/static/app.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert client.get("/static/style.css").status_code == 200


def test_interface_n_injecte_pas_de_html():
    """Le texte de l'API (LLM, corpus) doit passer par textContent : innerHTML
    n'est permis que pour les icônes, qui sont des constantes du fichier."""
    from pathlib import Path

    js = (Path(__file__).parents[1] / "src" / "web" / "app.js").read_text("utf-8")
    lignes = [x for x in js.splitlines() if "innerHTML" in x]
    assert len(lignes) == 1 and "ICONES[nom]" in lignes[0]
    assert "insertAdjacentHTML" not in js and "outerHTML" not in js


def test_gemini_surcharge_abstention_technique():
    s, _ = service(3.0, FauxAssistant(erreur=ServiceSurcharge("503")))
    r = s.demander("Question ?")
    assert r.statut == "abstention" and r.motif == "llm_indisponible"
