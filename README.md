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

## Lancer l'assistant

Prérequis : index construit (jours 2-3), clé `GEMINI_API_KEY` dans `.env`, et
décideur d'abstention produit par `python -m src.eval.abstention` (jour 7).

```bash
.venv/Scripts/python -m uvicorn src.api.app:app --port 8000
```

- Interface : http://localhost:8000 (arabe : `?lang=ar`)
- Démonstration sans appel au LLM : `?demo=repondu` ou `?demo=abstention`
- Documentation de l'API : http://localhost:8000/docs

L'API répond par une réponse sourcée (`statut: repondu`) ou par une abstention
motivée qui montre les meilleurs passages trouvés. Chaque réponse est
vérifiée par un modèle NLI local : `faithfulness` est la part de ses affirmations
soutenues par les articles qu'elle cite (`python -m src.eval.attribution` pour
l'évaluation). Chaque requête est enregistrée
dans la table `ops.requetes` (latences, confiance, tokens).

## Documentation

- [docs/decisions.md](docs/decisions.md) : décisions et compromis
- [docs/journal.md](docs/journal.md) : journal de construction
- [docs/plan-initial.md](docs/plan-initial.md) : plan de départ
