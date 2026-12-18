-- Exécuté une seule fois, à la création du volume pg_data, sur la base POSTGRES_DB.
-- Le schéma métier (documents, passages) est appliqué ensuite par le code (jour 3),
-- de façon idempotente : ce fichier ne contient que ce qui exige les droits d'initialisation.

CREATE EXTENSION IF NOT EXISTS vector;

-- Base séparée pour le suivi MLflow : ses tables ne se mêlent pas au schéma métier
CREATE DATABASE mlflow;
