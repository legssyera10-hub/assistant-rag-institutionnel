# Assistant RAG institutionnel

Recherche sémantique fiable sur un corpus institutionnel bilingue (français / arabe),
avec abstention calibrée et vérification automatique de l'attribution des réponses.

> Projet en construction. Les chiffres seront publiés ici une fois mesurés.

## Démarrage

Prérequis : Docker Desktop, Python 3.12.

```bash
cp .env.example .env               # puis choisir un mot de passe PostgreSQL
docker compose up -d --wait        # PostgreSQL + pgvector (5433), MLflow (5001)
py -3.12 -m venv .venv
.venv/Scripts/pip install -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python -m pytest -q
```

## Documentation

- [docs/decisions.md](docs/decisions.md) : décisions et compromis
- [docs/journal.md](docs/journal.md) : journal de construction
- [docs/plan-initial.md](docs/plan-initial.md) : plan de départ
