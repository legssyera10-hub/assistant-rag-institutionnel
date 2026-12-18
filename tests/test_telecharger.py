from src.ingestion.telecharger import hash_corpus, sha256_fichier


def test_hash_corpus_independant_de_l_ordre():
    a = {"chemin": "bsard/articles.csv", "sha256": "aa"}
    b = {"chemin": "egylaw/train.parquet", "sha256": "bb"}
    assert hash_corpus([a, b]) == hash_corpus([b, a])


def test_hash_corpus_change_si_un_fichier_change():
    a = {"chemin": "bsard/articles.csv", "sha256": "aa"}
    assert hash_corpus([a]) != hash_corpus([{**a, "sha256": "ab"}])


def test_sha256_fichier(tmp_path):
    p = tmp_path / "f.txt"
    p.write_bytes(b"abc")
    attendu = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_fichier(p) == attendu
