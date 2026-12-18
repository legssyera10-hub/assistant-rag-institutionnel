import pytest

from src.index.decoupage import ConfigDecoupage, decouper
from src.index.indexer import ecrire
from src.retrieval.dense import IndexDenseMemoire, rechercher

pytestmark = pytest.mark.integration


def unitaire(i, dim=384):
    v = [0.0] * dim
    v[i] = 1.0
    return v


def un_token(texte):
    return [(0, len(texte))]


def test_ecriture_puis_recherche_dense(db):
    config = ConfigDecoupage(nom="test-integration")
    docs = [
        {
            "doc_id": f"test:{i}",
            "source": "test",
            "langue": "fr",
            "titre": f"Art. {i}",
            "section": None,
            "texte": f"Texte numéro {i}.",
            "meta": {},
        }
        for i in range(3)
    ]
    lignes = [
        (d, p, p.texte)
        for d in docs
        for p in decouper(d["doc_id"], d["texte"], un_token, config)
    ]
    # Tout dans une transaction annulée : la base de travail n'est pas touchée
    with db.transaction(force_rollback=True):
        ecrire(db, config, "hash-test", docs, lignes, [unitaire(i) for i in range(3)])
        res = rechercher(db, unitaire(1), config=config.nom, k=2)
        assert res[0].doc_id == "test:1"
        assert res[0].score == pytest.approx(1.0)
        assert res[1].score == pytest.approx(0.0)
        (n,) = db.execute(
            "SELECT n_passages FROM indexations WHERE config = %s", (config.nom,)
        ).fetchone()
        assert n == 3

        # La version en mémoire classe exactement comme la version SQL
        memoire = IndexDenseMemoire(db, config.nom)
        requete = [0.6, 0.8] + [0.0] * 382
        sql = rechercher(db, requete, config=config.nom, k=3)
        mem = memoire.rechercher(requete, k=3)
        assert [r.passage_id for r in mem] == [r.passage_id for r in sql]
        assert [r.score for r in mem] == pytest.approx([r.score for r in sql])
