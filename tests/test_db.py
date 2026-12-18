import pytest

pytestmark = pytest.mark.integration


def test_extension_vector_installee(db):
    row = db.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    assert row is not None, "extension pgvector absente : image pgvector/pgvector ?"


def test_distance_cosinus(db):
    # Vérifie l'opérateur utilisé par la recherche dense : <=> = distance cosinus
    (d,) = db.execute("SELECT '[1,0]'::vector <=> '[0,1]'::vector").fetchone()
    assert d == pytest.approx(1.0)
