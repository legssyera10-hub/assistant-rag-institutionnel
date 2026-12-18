import pytest

from src.index import embeddings as emb


@pytest.fixture
def encodeur(monkeypatch):
    """Remplace le modèle : enregistre ce qu'il reçoit, rend des vecteurs factices."""
    appels = []

    def faux(textes, batch_size):
        appels.append(list(textes))
        return [[float(len(t))] for t in textes]

    monkeypatch.setattr(emb, "_encoder", faux)
    return appels


def test_prefixe_passage(encodeur, tmp_path):
    emb.embed_passages(["Le délai est de quinze jours."], cache_dir=tmp_path)
    assert encodeur == [["passage: Le délai est de quinze jours."]]


def test_prefixe_question(encodeur, tmp_path):
    emb.embed_question("Quel est le délai ?", cache_dir=tmp_path)
    assert encodeur == [["query: Quel est le délai ?"]]


def test_meme_texte_question_et_passage_ne_partagent_pas_le_cache(encodeur, tmp_path):
    emb.embed_passages(["délai"], cache_dir=tmp_path)
    emb.embed_question("délai", cache_dir=tmp_path)
    assert encodeur == [["passage: délai"], ["query: délai"]]


def test_second_passage_ne_rappelle_pas_le_modele(encodeur, tmp_path):
    emb.embed_passages(["a", "b"], cache_dir=tmp_path)
    emb.embed_passages(["b", "a", "c"], cache_dir=tmp_path)
    assert encodeur == [["passage: a", "passage: b"], ["passage: c"]]


@pytest.mark.modele
def test_textes_a_vectoriser_tiennent_dans_la_limite_e5():
    """Avec le vrai tokenizer : en-tête long + article très long, rien n'est tronqué."""
    from src.index.decoupage import ConfigDecoupage
    from src.index.indexer import preparer

    tok = emb.tokeniseur()
    doc = {
        "doc_id": "bsard:1",
        "source": "bsard",
        "langue": "fr",
        "titre": "Art. 488bis, Code Civil (Livre I, Titre XI, Chapitre Ibis)",
        "section": "Des personnes, De la majorité et des personnes protégées " * 3,
        "texte": "§ 1er. Le juge de paix désigne un administrateur. " * 300,
    }
    lignes = preparer([doc], tok, ConfigDecoupage())
    assert len(lignes) > 1
    for _, _, t in lignes:
        assert len(tok(emb.PREFIXE_PASSAGE + t)) + 2 <= emb.LIMITE_TOKENS
