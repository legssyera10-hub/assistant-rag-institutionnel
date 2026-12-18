# Serveur de suivi MLflow : expériences dans PostgreSQL (base `mlflow`), graphiques et
# fichiers dans le volume /mlartifacts. --serve-artifacts : les clients passent par le
# serveur pour les fichiers, ils n'ont pas besoin d'accéder au volume.
FROM python:3.12-slim-bookworm

RUN pip install --no-cache-dir mlflow==3.17.1 psycopg2-binary==2.9.10

EXPOSE 5000
