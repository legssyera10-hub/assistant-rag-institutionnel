# Assistant RAG institutionnel

Assistant de questions juridiques en **français** (codes belges) et en **arabe** (statut
personnel égyptien) qui **cite ses sources ou s'abstient**. Il ne répond que si une
confiance calibrée dépasse un seuil choisi par langue, et chaque réponse est vérifiée
affirmation par affirmation contre les articles qu'elle cite.

![CI](https://github.com/legssyera10-hub/assistant-rag-institutionnel/actions/workflows/ci.yml/badge.svg)

![Interface : réponse sourcée, vérification et confiance calibrée](docs/figures/interface.png)

> **État :** première version complète. L'évaluation de la génération tourne sur
> l'offre gratuite de Gemini (20 appels par jour) : les mesures marquées
> *en cours* seront complétées à la fin des lots quotidiens.

## Chiffres clés

Tous mesurés sur ce dépôt, sans arrondi flatteur. Le français et l'arabe sont toujours
rapportés séparément (D-22) : les corpus n'ont pas la même taille.

| Mesure | Français | Arabe |
|---|---|---|
| Corpus | 6 250 articles de 7 codes belges (BSARD) | 125 extraits (EgyLaw-Squad) |
| Passages indexés | 7 895 | 152 |
| Jeu d'évaluation | 1 014 questions, dont 64 non répondables | 658 questions, dont 23 non répondables |
| hit@5, recherche hybride (1 585 questions répondables) | 0,466 | 0,907 |
| Gain de l'hybride sur BM25 (hit@5) | +8,0 pts (établi) | +4,3 pts (établi) |
| Gain de la normalisation arabe sur BM25 (MRR) | — | +3,1 pts (établi) |
| Gain du reranking (test, MRR) | +1,6 pt (non établi) | +8,1 pts (établi) |
| ECE de la confiance, avant → après calibration (test) | 0,118 → 0,043 (les deux langues) | |
| Couverture / erreur réelle au seuil retenu (test) | 15 % / 21,8 % | 75 % / 2,1 % |
| Non répondables recevant une réponse (test) | 1 / 43 au total | |
| Cas témoins du vérificateur d'attribution | 18 / 18 | |
| Faithfulness moyenne | *en cours* | *en cours* |
| Accord vérificateur / annotation humaine | *en cours (40 réponses)* | |
| Latence | recherche 2,7 s (médiane, CPU) ; génération 25 à 60 s (offre gratuite) ; vérification 2,2 s | |

« Établi » : l'intervalle de confiance à 95 % de l'écart (bootstrap apparié, 5 000
tirages) exclut zéro. Le gain de 3,1 pts est celui de la normalisation seule (alef,
ya, chiffres) ; la racinisation légère, retenue, ajoute +0,9 pt de MRR non établi
(hit@5 : +2,4 pts, établi).

**Lecture honnête.** L'arabe est facile pour la recherche (125 extraits, questions
proches du texte) ; le français est difficile (questions de citoyens en langage
courant, articles juridiques). Le système le sait : il répond à 75 % des questions
arabes avec 2 % d'erreur, et à seulement 15 % des questions françaises, avec encore
22 % d'erreur. La limite française vient de la recherche, pas du seuil (D-58).

## Comment ça marche

```mermaid
flowchart LR
    Q[Question FR / AR] --> R[Recherche hybride<br/>BM25 + e5, fusion RRF]
    R --> X[Reranking<br/>cross-encodeur, 10 premiers]
    X --> C{Confiance calibrée<br/>≥ seuil de la langue ?}
    C -- non --> A[Abstention motivée<br/>+ passages trouvés<br/>aucun appel au LLM]
    C -- oui --> G[Gemini lit les 5 articles<br/>et cite leurs identifiants]
    G --> K{Citations valides ?<br/>INFORMATION_ABSENTE ?}
    K -- non --> A
    K -- oui --> V[Vérification NLI<br/>affirmation par affirmation]
    V --> S[Réponse sourcée<br/>+ faithfulness]
```

1. **Recherche.** BM25 (avec racinisation légère de l'arabe) et recherche dense
   (`multilingual-e5-small`, pgvector) sont fusionnées par RRF, puis un cross-encodeur
   multilingue reclasse les 10 premiers documents.
2. **Abstention avant génération.** Trois signaux du reranking (score du premier,
   marge sur le deuxième, moyenne des trois premiers) et la langue donnent une
   probabilité calibrée que la réponse soit dans les 5 sources. Sous le seuil, le
   système s'abstient **sans appeler le LLM** et montre ce qu'il a trouvé.
3. **Génération ancrée.** Gemini 3.5 Flash reçoit les 5 articles entiers, doit citer
   chaque affirmation par l'identifiant de l'article, ou répondre `INFORMATION_ABSENTE`.
   Une citation inventée fait rejeter la réponse.
4. **Vérification d'attribution.** La réponse est découpée en affirmations ; un modèle
   NLI local (mDeBERTa multilingue) juge si les articles cités impliquent chacune
   d'elles. Le score est renvoyé avec la réponse et affiché.
5. **Observabilité.** Chaque requête est journalisée dans PostgreSQL (latences,
   confiance, tokens, faithfulness) ; chaque évaluation est un run MLflow.

## Calibration et abstention

| Diagramme de fiabilité | Courbe risque-couverture |
|---|---|
| ![Diagramme de fiabilité](docs/figures/fiabilite.png) | ![Courbe risque-couverture](docs/figures/risque_couverture.png) |

La confiance brute (sigmoïde du score) surestime la confiance basse ; après
calibration (régression logistique sur les signaux et la langue, choisie sur dev par
le score de Brier), l'ECE passe de 0,118 à 0,043. La courbe risque-couverture montre
le compromis : en arabe, on peut répondre à presque tout avec peu d'erreurs ; en
français, aucun seuil ne descend sous ~20 % d'erreur.

### Expérience morphologique (BM25, 635 questions arabes)

| Configuration | hit@5 | MRR | Écart de MRR vs B |
|---|---|---|---|
| A — texte brut | 0,850 | 0,728 | −3,1 pts (établi) |
| B — normalisation (alef, ya, chiffres) | 0,865 | 0,759 | — |
| C — B + ة → ه | 0,868 | 0,763 | +0,4 pt (établi, négligeable) |
| **D — racinisation légère (retenue)** | **0,888** | **0,768** | +0,9 pt (non établi ; hit@5 +2,4 établi) |
| E — racine ISRI | 0,872 | 0,738 | −2,1 pts ; −3,0 vs D (établi) |

La racine complète sur-généralise (« طلق » regroupe divorce, divorcée, répudier) :
la racinisation légère fait mieux.

## Décisions et compromis

Les principales ; les 60 décisions datées, avec leurs coûts, sont dans
[docs/decisions.md](docs/decisions.md).

- **RRF plutôt qu'une somme pondérée.** Les scores BM25 et cosinus ne sont pas sur la
  même échelle ; les rangs, si. Coût : on perd l'intensité des scores (D-41).
- **Non répondables dans le jeu (87, écrites ou validées à la main).** Sans elles,
  l'abstention ne se mesure pas : un système qui répond toujours aurait un score
  parfait. Coût : annotation longue, métriques de recherche à `nan` sur ces
  questions (D-07, D-13).
- **Un article = un passage.** En droit, l'unité de citation est l'article ; seuls
  les articles trop longs pour le modèle sont découpés (D-29).
- **Seuil calibré, par langue, avec un plafond de non répondables.** Un seuil unique
  cachait 26 % d'erreur en français ; un seuil par langue seul répondait aux 13 non
  répondables arabes du test. Le plafond corrige les deux (D-52, D-58).
- **Reranking adopté sur 10 documents.** Gain établi en arabe, faible en français,
  pour 2,6 s de plus par question sur CPU (D-44).
- **Abstention décidée avant le LLM.** Une question sous le seuil ne consomme aucun
  appel, ce qui compte avec 20 appels gratuits par jour (D-54).
- **Vérificateur local, testé contre ses pièges.** Le NLI seul laisse passer
  « quinze jours » pour « quinze jours ouvrables » (0,98) ; un garde-fou explicite sur
  la nature des délais le corrige (D-59, D-60).

## Limites

- **Corpus de démonstration.** 6 375 documents, droit belge daté de mai 2021 et
  extraits égyptiens sans numéros de loi : les chiffres ne se généralisent ni à un
  autre corpus ni à 100 000 documents.
- **Asymétrie des langues.** L'arabe compte 125 extraits : sa recherche est facile
  par construction, ses scores ne sont pas comparables à ceux du français.
- **Français faible.** Environ 22 % d'erreur même au seuil retenu, sur 78 réponses
  seulement (incertitude d'environ ±9 points).
- **Annotation par une seule personne.** Questions écrites par l'auteur sans regarder
  les sorties du système ; pas d'accord inter-annotateurs humain (D-08).
- **Le vérificateur est un modèle.** Il a son propre taux d'erreur, mesuré contre
  l'annotation humaine (*en cours*), et une affirmation qui combine deux passages
  éloignés d'un article peut être jugée non soutenue à tort.
- **Génération sur offre gratuite.** 20 appels par jour, 25 à 60 s par appel :
  l'évaluation s'étale sur plusieurs jours et l'API partage ce quota.
- **Pas d'OCR.** Les sources sont déjà en texte : l'extraction de PDF scannés,
  prévue pour un corpus institutionnel réel, n'est pas testée ici.

## Démarrage

Prérequis : Docker Desktop, Python 3.12, une clé gratuite Google AI Studio.

```bash
cp .env.example .env                  # mot de passe PostgreSQL, clé GEMINI_API_KEY
docker compose up -d --wait           # PostgreSQL + pgvector (5433), MLflow (5001)
py -3.12 -m venv .venv
.venv/Scripts/pip install -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python -m pytest -q     # tests (les modèles se téléchargent au 1er lancement)
```

Construire le corpus et l'index, puis le décideur d'abstention :

```bash
.venv/Scripts/python -m src.ingestion.telecharger   # BSARD + EgyLaw, révisions figées, manifeste
.venv/Scripts/python -m src.ingestion.corpus        # extraction du sous-ensemble (7 codes + EgyLaw)
.venv/Scripts/python -m src.index.indexer           # passages, vecteurs e5, pgvector
.venv/Scripts/python -m src.eval.abstention         # calibration, seuils (data/abstention)
```

Lancer l'assistant :

```bash
.venv/Scripts/python -m uvicorn src.api.app:app --port 8000
```

- Interface : http://localhost:8000 (arabe : `?lang=ar`)
- Démonstration sans appel au LLM : `?demo=repondu` ou `?demo=abstention`
- API : `POST /ask`, `GET /documents/{doc_id}`, `GET /sante` ; documentation sur `/docs`

Reproduire les évaluations (résultats dans MLflow, http://localhost:5001) :

```bash
.venv/Scripts/python -m src.eval.recherche --methode hybride-rerank   # recherche
.venv/Scripts/python -m src.eval.abstention     # calibration et seuils
.venv/Scripts/python -m src.eval.generation     # génération (lot quotidien, quota)
.venv/Scripts/python -m src.eval.attribution    # vérification d'attribution
```

## Structure

```text
src/
  ingestion/     sources figées, extraction, normalisation FR/AR
  index/         découpage par article, embeddings e5, pgvector
  retrieval/     BM25, dense, RRF, reranking, chaîne commune
  abstention/    signaux, calibration, décideur exporté
  generation/    prompt, client Gemini (cache, quota), réponse citée
  verification/  affirmations, juge NLI, cas témoins
  api/           FastAPI, contrat typé, journal ops.requetes
  web/           interface (HTML/CSS/JS, sans build)
  eval/          harnais d'évaluation et runs MLflow
eval/            jeu annoté, guide d'annotation, annotations humaines
docs/            décisions, journal, plan, figures
```

## Technologies

Python 3.12 · Sentence-Transformers / Transformers (e5, cross-encodeur, mDeBERTa NLI)
· PostgreSQL + pgvector · scikit-learn · FastAPI · Gemini API · MLflow · Docker ·
GitHub Actions.

## Données

- [BSARD](https://huggingface.co/datasets/maastrichtlawtech/bsard) : articles de loi
  belges et questions annotées par des juristes, CC BY-NC-SA 4.0.
- [EgyLaw-Squad](https://huggingface.co/datasets/BoodyAhmedHamdy/EgyLaw-Squad) :
  questions-réponses sur le statut personnel égyptien, MIT.

Les textes ne sont pas republiés dans ce dépôt : le script d'ingestion les télécharge
à une révision figée et enregistre leurs empreintes SHA-256 dans `corpus/manifest.json`.

## Documentation

- [docs/decisions.md](docs/decisions.md) : décisions et compromis, datés
- [docs/journal.md](docs/journal.md) : journal de construction, jour par jour
- [eval/guide.md](eval/guide.md) : guide d'annotation
- [docs/plan-initial.md](docs/plan-initial.md) : plan de départ
