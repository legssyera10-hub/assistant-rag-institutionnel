-- Schéma métier, appliqué par src/index/indexer.py (idempotent : rejouable sans effet).
-- La recherche lexicale (BM25) est en Python, en mémoire (D-09) : pas d'index tsvector.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id   TEXT PRIMARY KEY,
    source   TEXT NOT NULL,
    langue   TEXT NOT NULL,
    titre    TEXT NOT NULL,
    section  TEXT,
    n_car    INT  NOT NULL,
    meta     JSONB NOT NULL DEFAULT '{}'
);

-- Une indexation = un découpage + un modèle d'embedding sur un corpus extrait donné.
-- Plusieurs configurations coexistent pour être comparées (jour 5).
CREATE TABLE IF NOT EXISTS indexations (
    config           TEXT PRIMARY KEY,
    hash_extraction  TEXT NOT NULL,    -- sha256 de corpus/extracted/documents.jsonl
    modele           TEXT NOT NULL,
    revision         TEXT NOT NULL,
    parametres       JSONB NOT NULL,
    n_passages       INT  NOT NULL,
    cree_le          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS passages (
    passage_id  TEXT PRIMARY KEY,           -- hash(config, doc_id, ordre)
    config      TEXT NOT NULL REFERENCES indexations(config) ON DELETE CASCADE,
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id),
    ordre       INT  NOT NULL,
    char_debut  INT  NOT NULL,              -- position dans le texte original du document
    char_fin    INT  NOT NULL,
    langue      TEXT NOT NULL,
    texte       TEXT NOT NULL,              -- original, pour l'affichage et la citation
    texte_norm  TEXT NOT NULL,              -- normalisé, pour la recherche lexicale
    n_tokens    INT  NOT NULL,
    embedding   vector(384) NOT NULL,
    UNIQUE (config, doc_id, ordre)
);

-- Pas d'index HNSW (D-28) : à ~8 000 passages le parcours exact prend quelques ms, il
-- est déterministe (pas de bruit d'approximation dans les mesures) et reste exact
-- avec le filtre sur `config`.
CREATE INDEX IF NOT EXISTS passages_config ON passages (config);
