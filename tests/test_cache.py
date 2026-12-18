import json

import pytest

from src.utils.cache import cache_path, cached, cached_batch


def test_cached_batch_ne_calcule_que_les_manquants(tmp_path):
    appels = []

    def calcul(lot):
        appels.append(lot)
        return [t.upper() for t in lot]

    assert cached_batch("ns", ["a", "b"], calcul, root=tmp_path) == ["A", "B"]
    assert cached_batch("ns", ["b", "c", "c"], calcul, root=tmp_path) == ["B", "C", "C"]
    assert appels == [["a", "b"], ["c"]]  # « c » en double : calculé une fois


def test_cached_batch_refuse_un_nombre_de_valeurs_incoherent(tmp_path):
    with pytest.raises(ValueError, match="1 valeurs pour 2"):
        cached_batch("ns", ["a", "b"], lambda lot: ["x"], root=tmp_path)


class Compteur:
    """Fonction de calcul qui compte ses appels : le cache doit l'épargner."""

    def __init__(self, valeur):
        self.valeur, self.appels = valeur, 0

    def __call__(self):
        self.appels += 1
        return self.valeur


def test_deuxieme_appel_ne_recalcule_pas(tmp_path):
    f = Compteur([0.1, 0.2, 0.3])
    assert cached("embed/m@v1", "texte", f, root=tmp_path) == [0.1, 0.2, 0.3]
    assert cached("embed/m@v1", "texte", f, root=tmp_path) == [0.1, 0.2, 0.3]
    assert f.appels == 1


def test_changer_de_modele_invalide_le_cache(tmp_path):
    # Même texte, deux modèles : jamais le vecteur de l'un servi pour l'autre
    a, b = Compteur("vecteur-A"), Compteur("vecteur-B")
    assert cached("embed/e5-small@v1", "texte", a, root=tmp_path) == "vecteur-A"
    assert cached("embed/e5-base@v1", "texte", b, root=tmp_path) == "vecteur-B"
    assert (a.appels, b.appels) == (1, 1)


def test_texte_arabe_aller_retour_utf8(tmp_path):
    # Régression : sans encoding="utf-8", Windows écrit en cp1252 et échoue ici
    texte = "المادة ١٢ : أجل الطعن خمسة عشر يوما"
    assert cached("llm/x@v1", texte, lambda: texte, root=tmp_path) == texte
    brut = cache_path(tmp_path, "llm/x@v1", texte).read_bytes().decode("utf-8")
    assert texte in brut  # stocké lisible (ensure_ascii=False), pas en \uXXXX


def test_fichier_corrompu_est_recalcule(tmp_path):
    f = Compteur(42)
    p = cache_path(tmp_path, "ns", "cle")
    p.parent.mkdir(parents=True)
    p.write_text('{"v": 4', encoding="utf-8")  # JSON tronqué (arrêt brutal simulé)
    assert cached("ns", "cle", f, root=tmp_path) == 42
    assert f.appels == 1
    assert json.loads(p.read_text(encoding="utf-8")) == {"v": 42}


def test_aucun_fichier_temporaire_ne_reste(tmp_path):
    for i in range(5):
        cached("ns", f"cle{i}", lambda i=i: i, root=tmp_path)
    assert not list(tmp_path.rglob("*.tmp"))
    assert len(list(tmp_path.rglob("*.json"))) == 5


def test_calcul_en_echec_ne_laisse_rien_en_cache(tmp_path):
    def echoue():
        raise TimeoutError("API indisponible")

    try:
        cached("ns", "cle", echoue, root=tmp_path)
    except TimeoutError:
        pass
    assert not cache_path(tmp_path, "ns", "cle").exists()
