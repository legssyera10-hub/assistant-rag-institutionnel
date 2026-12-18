# Assistant RAG v2 — plan de reconstruction en 10 jours
## Recherche sémantique fiable sur corpus institutionnel bilingue

**Objectif :** reconstruire le projet proprement, au niveau d'exigence du pipeline jobmarket-ma, et en faire le **prototype de première année de ta thèse**.

**Durée :** 10 jours ouvrés, 5 à 6 h/jour. À 3 h/jour, compte 3 semaines.

**Ce que tu dois pouvoir dire à la fin :** « Le système sait quand il ne sait pas. Je l'ai mesuré sur un jeu annoté qui contient des questions sans réponse, mon seuil d'abstention est calibré et non empirique, et je vérifie automatiquement que chaque réponse est soutenue par sa source. »

---

# PARTIE 0 — CE QUI CHANGE PAR RAPPORT À LA V1

C'est la partie la plus importante du document. Si tu reconstruis à l'identique, tu perds dix jours.

| | v1 (2026) | v2 |
|---|---|---|
| **Jeu de test** | 50 questions, toutes répondables | ~180 questions, dont **30 % sans réponse dans le corpus** |
| **Abstention** | seuil empirique, « ça marchait » | seuil **calibré**, ECE mesuré, courbe risque-couverture |
| **« 88 % sourcées »** | vérifié à la main | **vérification automatisée**, et le vérificateur lui-même validé |
| **Langues** | français | **français + arabe**, avec l'expérience morphologique |
| **Ordre de travail** | système d'abord, évaluation après | **harnais d'évaluation d'abord**, système ensuite |
| **Industrialisation** | aucun test, aucune CI | tests, CI, MLflow, reproductible, déployé |
| **Dépôt** | perdu | public, documenté, lié au CV |

**Le renversement central :** en v1 tu as construit puis mesuré. En v2 tu mesures d'abord. C'est exactement la leçon que porte ton sujet de thèse, et c'est ce qui rend les chiffres crédibles.

**Le fil rouge :** le corpus est un *paramètre*, pas une fondation. Tu le démontres sur de la documentation institutionnelle ; en année 1 de thèse tu branches le corpus juridique et tout le harnais suit.

---

# PARTIE 1 — LES DÉCISIONS À PRENDRE AVANT DE COMMENCER

## 1.1 Le corpus

**Contrainte juridique, à respecter strictement :**
- Les **textes de loi et règlements publics** ne sont pas protégés par le droit d'auteur. Une édition commentée l'est.
- Un document institutionnel public (règlement intérieur, guide étudiant, décret) est consultable, mais **tu ne le republies pas dans ton dépôt GitHub**. Même règle que pour les annonces d'emploi au jour 6 du pipeline.
- Le dépôt contient : le code, les métadonnées, le jeu d'évaluation (questions + identifiants de passages). **Pas les PDF.**

**Composition recommandée (~120 à 200 documents) :**

| Part | Source | Langue | Rôle |
|---|---|---|---|
| ~60 % | Documentation institutionnelle publique (règlements universitaires, guides, procédures) | FR | cœur, correspond à ton CV |
| ~30 % | Textes réglementaires publiés (Bulletin Officiel, décrets) | **AR + FR** | le volet bilingue, et l'amorce de la thèse |
| ~10 % | Documents « bruités » volontairement : scannés, mal structurés, tableaux | FR/AR | pour que l'extraction soit testée en conditions réelles |

**Verrouille le corpus au jour 2 et ne le touche plus.** Un corpus qui bouge invalide toutes tes mesures antérieures. Versionne-le par un hash de l'ensemble des fichiers.

## 1.2 Le budget mémoire — contrainte structurante

Ta machine a 7,8 Go et swappait lourdement pendant le pipeline. Conçois pour ça dès le départ.

| Composant | Choix | Empreinte |
|---|---|---|
| Embeddings | `intfloat/multilingual-e5-small` (384 dim) | ~470 Mo |
| Alternative plus forte | `multilingual-e5-base` | ~1,1 Go — à n'essayer que si la petite sature |
| Reranking | optionnel, **mesure son apport avant de le garder** | ~90 Mo à 1 Go |
| NLI (attribution) | `mDeBERTa-v3-xnli` ou LLM-as-judge via API | ~560 Mo ou 0 |
| Génération | **API uniquement** (Gemini, comme en v1) | 0 |
| Base | PostgreSQL + pgvector | ~300 Mo |

**La règle d'or de ce projet :** tout ce qui coûte (embeddings, appels LLM) est **mis en cache sur disque**, indexé par un hash du texte et du nom de modèle. Sans ça, chaque relance de l'évaluation recoûte du temps et de l'argent, et tu finiras par ne plus la relancer.

## 1.3 Le piège à connaître sur e5

Les modèles E5 exigent des préfixes : `"query: "` devant une question, `"passage: "` devant un document. Si tu les oublies ou si tu les mets des deux côtés, tes scores chutent sans aucun message d'erreur.

Mets un test unitaire dessus dès le jour 3.

---

# PARTIE 2 — ARCHITECTURE CIBLE

```
documents bruts (hors dépôt)
        │
   [extraction]  ──► texte brut conservé, immuable, par document
        │
   [normalisation]  ──► FR + AR (alef, diacritiques, tatweel, chiffres)
        │
   [découpage]  ──► passages + métadonnées (doc, page, section, langue)
        │
        ├──► [embeddings] ──► pgvector (HNSW)      ─┐
        │                                           ├──► [recherche hybride RRF]
        └──► [index lexical BM25] ─────────────────┘            │
                                                        [reranking (optionnel)]
                                                                │
                                                      [décision d'abstention]
                                                           │           │
                                                    répondre      s'abstenir
                                                           │
                                                    [génération ancrée]
                                                           │
                                                 [vérification d'attribution]
                                                           │
                                                    réponse + sources
```

**En parallèle, et c'est le cœur du projet :**

```
jeu d'évaluation annoté (répondables + non-répondables)
        │
        ├──► métriques de recherche     (Recall@k, MRR, nDCG)
        ├──► métriques de génération    (faithfulness, pertinence)
        ├──► métriques d'abstention     (4 cas, risque-couverture)
        └──► calibration                (ECE, diagramme de fiabilité)
                    │
               tout tracé dans MLflow
```

---

# JOUR 1 — Socle technique

**Objectif :** l'infrastructure tourne, les tests passent, la CI est verte avant la première ligne de métier.

Tu connais la procédure, elle est identique au pipeline. Les différences :

### Les services

```yaml
services:
  postgres:
    image: pgvector/pgvector:pg16        # ← pas postgres:16
    environment:
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: rag
    ports: ["127.0.0.1:5432:5432"]       # ← local uniquement, dès le jour 1
    volumes: ["pg_data:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U rag"]

  mlflow:
    build: { context: ., dockerfile: docker/mlflow.Dockerfile }
    ports: ["127.0.0.1:5000:5000"]
    # rappel jour 8 du pipeline : désactiver les processus GenAI
    # sinon 1,65 Go au repos au lieu de 421 Mo
```

**Pas de MinIO ici.** Les documents sont sur disque, les embeddings en base. Un service de moins à nourrir en mémoire.

### Structure

```
rag-assistant/
├── docker-compose.yml
├── requirements.txt
├── .env  /  .env.example  /  .gitignore
├── corpus/              # ← dans .gitignore, jamais commité
├── src/
│   ├── ingestion/       # extraction, normalisation
│   ├── index/           # chunking, embeddings, bm25, pgvector
│   ├── retrieval/       # lexical, dense, hybride, reranking
│   ├── generation/      # prompt, appel LLM, citations
│   ├── abstention/      # seuil, calibration
│   ├── verification/    # attribution, faithfulness
│   ├── eval/            # harnais, métriques
│   └── utils/           # config, cache, logs
├── eval/
│   ├── questions.jsonl  # ← versionné, c'est la contribution
│   └── guide.md         # protocole d'annotation
├── tests/
├── docs/
│   ├── journal.md
│   └── decisions.md
└── .github/workflows/ci.yml
```

### Le cache, à écrire maintenant

C'est l'utilitaire le plus rentable du projet.

```python
# src/utils/cache.py
import hashlib, json
from pathlib import Path

CACHE = Path("data/cache")

def _key(namespace: str, payload: str) -> Path:
    h = hashlib.sha256(f"{namespace}::{payload}".encode()).hexdigest()
    return CACHE / namespace / h[:2] / f"{h}.json"

def cached(namespace: str, payload: str, compute):
    """Retourne la valeur en cache, sinon la calcule et l'enregistre."""
    p = _key(namespace, payload)
    if p.exists():
        return json.loads(p.read_text())["v"]
    v = compute()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"v": v}, ensure_ascii=False))
    return v
```

Le namespace contient le **nom et la version du modèle**. Changer de modèle d'embedding invalide automatiquement le cache — sinon tu compares des vecteurs produits par deux modèles différents sans t'en apercevoir.

**Fini quand :** les services sont healthy, `SELECT * FROM pg_extension WHERE extname='vector'` renvoie une ligne, 5 tests passent, la CI est verte sur GitHub.

---

# JOUR 2 — Corpus et extraction

**Objectif :** du texte propre, traçable, immuable.

### Le principe d'immuabilité, repris du pipeline

Le texte extrait est écrit une fois et n'est jamais modifié. Si ta logique de normalisation change, tu rejoues depuis le texte extrait, sans ré-extraire.

```
corpus/raw/        ← les PDF/DOCX originaux (hors dépôt)
corpus/extracted/  ← un .jsonl par document, immuable
corpus/manifest.json  ← hash de chaque fichier source + date + licence
```

Le **manifeste** est essentiel : il dit quels documents composaient le corpus au moment d'une mesure. Sans lui, tes chiffres ne sont pas reproductibles.

### L'extraction

| Format | Outil | Piège |
|---|---|---|
| PDF texte | `pymupdf` (fitz) | garder le **numéro de page** : c'est l'unité de citation |
| PDF scanné | `pytesseract` + `tesseract-ocr-ara` | l'OCR arabe est médiocre ; marquer ces documents `ocr: true` |
| DOCX | `python-docx` | les tableaux se perdent si on ne les traite pas |
| HTML | `BeautifulSoup`, texte par blocs | ne couper qu'aux balises de bloc — exactement le bug du jour 6 du pipeline |

**Conserve pour chaque passage :** document, page, section (si détectable), langue, position de caractère. La citation en dépendra.

### La normalisation arabe — commence ici

C'est le point qui te distinguera auprès de Pr. Boudchiche.

```python
import re, unicodedata

DIACRITICS = re.compile(r"[ً-ٰٟ]")   # harakat
TATWEEL    = re.compile(r"ـ")
ALEF       = re.compile(r"[آأإٱ]")  # آ أ إ ٱ
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

def normalize_ar(t: str, *, fold_ya=True, fold_ta_marbuta=False) -> str:
    t = unicodedata.normalize("NFKC", t)
    t = DIACRITICS.sub("", t)
    t = TATWEEL.sub("", t)
    t = ALEF.sub("ا", t)                 # → ا
    if fold_ya:
        t = t.replace("ى", "ي")     # ى → ي
    if fold_ta_marbuta:
        t = t.replace("ة", "ه")     # ة → ه  (discutable)
    return t.translate(ARABIC_DIGITS)
```

**Les deux options sont exposées en paramètre, délibérément.** Replier ة sur ه est un choix contesté : ça augmente le rappel et dégrade la précision. Tu le mesureras au jour 5 au lieu d'en décider à l'aveugle.

**Fini quand :** chaque document est extrait, le manifeste existe, et tu as regardé à l'œil 5 extractions au hasard — dont une en arabe et une scannée.

---

# JOUR 3 — Découpage et indexation

**Objectif :** les passages sont en base, cherchables de deux façons.

### Le découpage — le choix le plus structurant

| Stratégie | Quand | Inconvénient |
|---|---|---|
| Taille fixe + recouvrement | ligne de base | coupe au milieu des phrases |
| Sémantique | texte continu | coûteux, instable |
| **Structurel** (titre, article, section) | **documents institutionnels** | demande un parseur par format |

**Pour ton corpus, c'est le structurel**, avec repli sur taille fixe quand la structure n'est pas détectable. Un article de règlement = un passage. C'est ce qui rend la citation utile : « article 12 » et non « page 4, quelque part ».

Paramètres de départ : **300–500 tokens par passage, 15 % de recouvrement**. Et rends-les configurables — tu compareras deux configurations au jour 5.

### Le schéma

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    doc_id        TEXT PRIMARY KEY,
    titre         TEXT NOT NULL,
    source        TEXT,
    langue        TEXT,
    date_doc      DATE,
    hash_fichier  TEXT NOT NULL,
    ocr           BOOLEAN DEFAULT FALSE
);

CREATE TABLE passages (
    passage_id    TEXT PRIMARY KEY,       -- hash(doc_id + position)
    doc_id        TEXT REFERENCES documents(doc_id),
    ordre         INT NOT NULL,
    page          INT,
    section       TEXT,
    langue        TEXT,
    texte         TEXT NOT NULL,          -- texte original, pour l'affichage
    texte_norm    TEXT NOT NULL,          -- normalisé, pour BM25
    n_tokens      INT,
    embedding     vector(384)
);

CREATE INDEX ON passages USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON passages USING gin (to_tsvector('simple', texte_norm));
```

**Deux colonnes de texte, c'est volontaire.** On cherche sur le normalisé, on affiche l'original. Sans ça, l'utilisateur voit un texte arabe sans diacritiques et se demande ce qui s'est passé.

**`'simple'` plutôt qu'une langue** : vérifie d'abord ce dont ta base dispose.

```sql
SELECT cfgname FROM pg_ts_config;
```

Si `arabic` n'y est pas, c'est normal — tu feras le travail morphologique en amont, en Python. C'est de toute façon ce que tu veux : c'est le sujet de ta thèse, pas une boîte noire de PostgreSQL.

### Les embeddings

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-small")

def embed_passages(textes: list[str]) -> list[list[float]]:
    return model.encode(
        [f"passage: {t}" for t in textes],   # ← le préfixe, obligatoire
        batch_size=16,                        # ← petit, ta RAM est limitée
        normalize_embeddings=True,            # ← pour la similarité cosinus
    ).tolist()

def embed_query(q: str) -> list[float]:
    return model.encode(f"query: {q}", normalize_embeddings=True).tolist()
```

Passe par le cache du jour 1. Réindexer 5 000 passages doit être gratuit la deuxième fois.

**Fini quand :** les passages sont en base avec leurs vecteurs, une recherche vectorielle brute renvoie des résultats plausibles sur 3 questions tapées à la main, et tu as un test qui vérifie que les préfixes `query:`/`passage:` sont bien appliqués.

---

# JOUR 4 — LE HARNAIS D'ÉVALUATION

**C'est le jour le plus important du projet.** Rien n'est branché sur un LLM pour l'instant, et c'est voulu.

## Le format d'une question

```jsonl
{"qid": "q001",
 "question": "Quel est le délai de dépôt d'un recours après la publication des résultats ?",
 "langue": "fr",
 "type": "factuelle",
 "passages_pertinents": ["p_4f2a1c", "p_4f2a1d"],
 "reponse_ref": "Quinze jours à compter de la date de publication.",
 "repondable": true,
 "difficulte": "simple"}

{"qid": "q142",
 "question": "ما هي شروط الحصول على منحة التفوق؟",
 "langue": "ar",
 "type": "factuelle",
 "passages_pertinents": ["p_9b3e77"],
 "reponse_ref": "…",
 "repondable": true,
 "difficulte": "simple"}

{"qid": "q171",
 "question": "Quel est le montant de l'indemnité de stage en entreprise ?",
 "langue": "fr",
 "type": "non_repondable",
 "passages_pertinents": [],
 "reponse_ref": null,
 "repondable": false,
 "motif_non_repondable": "hors_corpus"}
```

## La composition visée

| Catégorie | Part | Nombre | Rôle |
|---|---|---|---|
| Factuelle simple | 35 % | ~63 | la base |
| Multi-passages | 15 % | ~27 | exige deux sources |
| Reformulée / synonymes | 10 % | ~18 | met la recherche lexicale en difficulté |
| Arabe | 10 % | ~18 | le volet bilingue |
| Translingue (question FR → doc AR) | 5 % | ~9 | le cas difficile |
| **Non répondable** | **25 %** | **~45** | **l'essentiel** |

**Total : ~180 questions.**

### Les trois types de non-répondables — ne les confonds pas

| Motif | Exemple | Ce que ça teste |
|---|---|---|
| `hors_corpus` | sujet absent des documents | l'abstention de base |
| `hors_perimetre` | question personnelle, hors domaine | le refus de périmètre |
| `piege` | **le sujet est présent, la précision demandée ne l'est pas** | le cas le plus dur |

Le troisième est celui qui fait échouer tous les systèmes. Exemple : le corpus parle du recours et de son délai, la question demande le délai *pour une filière précise* qui n'est pas mentionnée. Un système naïf répond avec le délai général — c'est une hallucination parfaitement plausible.

**Mets-en au moins 15.** Ce sont eux qui donneront de la valeur à ton chiffre d'abstention.

## Le protocole d'annotation — à respecter

1. **Écris les questions sans regarder ce que le système répond.** Sinon tu écris des questions que ton système sait traiter.
2. Pour chaque question répondable, va chercher le passage à la main et note son identifiant.
3. Note aussi la réponse de référence, courte, en reprenant les termes du document.
4. **Annote par lots de 30**, sur plusieurs jours. L'annotation fatigue et la qualité chute.
5. **Fais réannoter 20 questions par quelqu'un d'autre**, et mesure l'accord (Cohen's kappa). Si l'accord est faible, c'est que ton guide est ambigu — corrige-le.

Écris le guide dans `eval/guide.md` : comment choisir les passages pertinents, quoi faire quand deux passages se recoupent, quand une question est considérée non-répondable.

## Les métriques de recherche

```python
def recall_at_k(pertinents: set[str], resultats: list[str], k: int) -> float:
    if not pertinents:          # non-répondable : non applicable
        return float("nan")
    return float(bool(pertinents & set(resultats[:k])))

def mrr(pertinents: set[str], resultats: list[str]) -> float:
    for i, p in enumerate(resultats, 1):
        if p in pertinents:
            return 1.0 / i
    return 0.0
```

**Note le `nan` sur les non-répondables.** Le Recall n'a aucun sens quand il n'y a rien à retrouver — c'est l'abstention qu'on mesurera sur elles. Confondre les deux fausse tout.

**Fini quand :** `eval/questions.jsonl` contient au moins 60 questions annotées (tu compléteras en continu), le guide est écrit, et les métriques sont testées sur un exemple jouet où tu connais la réponse à la main.

---

# JOUR 5 — Les trois stratégies, et la morphologie arabe

**Objectif :** reproduire le résultat de la v1, puis aller plus loin.

### Les trois branches

**Lexicale.** BM25 sur `texte_norm`.

```sql
SELECT passage_id,
       ts_rank_cd(to_tsvector('simple', texte_norm),
                  plainto_tsquery('simple', %s)) AS score
FROM passages
WHERE to_tsvector('simple', texte_norm) @@ plainto_tsquery('simple', %s)
ORDER BY score DESC LIMIT %s;
```

**Vectorielle.** Similarité cosinus sur pgvector.

```sql
SELECT passage_id, 1 - (embedding <=> %s::vector) AS score
FROM passages
ORDER BY embedding <=> %s::vector
LIMIT %s;
```

**Hybride.** Fusion par rang réciproque — plus robuste que de combiner des scores d'échelles différentes.

```python
def rrf(listes: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for liste in listes:
        for rang, pid in enumerate(liste, 1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rang)
    return sorted(scores, key=scores.get, reverse=True)
```

**Pourquoi RRF et pas une moyenne pondérée :** les scores BM25 et cosinus ne vivent pas sur la même échelle et ne sont pas comparables entre requêtes. Les rangs, si. C'est une réponse d'entretien.

### L'expérience morphologique — ta contribution originale

Mesure le Recall@5 de la **branche lexicale seule, sur les questions en arabe**, dans quatre configurations :

| Config | Traitement |
|---|---|
| A | texte brut |
| B | + normalisation (alef, diacritiques, tatweel, chiffres) |
| C | + repli ta marbuta (ة → ه) |
| D | + racinisation légère (ISRI via NLTK, ou Tashaphyne) |

```python
from nltk.stem.isri import ISRIStemmer
stemmer = ISRIStemmer()

def stem_ar(texte: str) -> str:
    return " ".join(stemmer.stem(m) for m in texte.split())
```

**Ce que tu vas probablement observer :** A est catastrophique, B apporte un gain important, C est ambigu (rappel ↑, précision ↓), D apporte encore du rappel au prix d'une sur-généralisation.

**C'est exactement le genre de tableau à montrer à Pr. Boudchiche.** Et c'est l'occasion de lui poser la bonne question : *Alkhalil Morpho Sys donnerait-il mieux qu'ISRI sur ce corpus ?* Tu arrives avec une mesure, pas avec une demande.

### Le tableau à produire

| Stratégie | Recall@5 global | Recall@5 FR | Recall@5 AR | MRR |
|---|---|---|---|---|
| Lexicale | | | | |
| Vectorielle | | | | |
| Hybride | | | | |

Tout dans MLflow, un run par configuration.

**Fini quand :** le tableau est rempli, l'hybride gagne (ou tu sais expliquer pourquoi non), et l'expérience morphologique a ses quatre lignes.

---

# JOUR 6 — Reranking et génération ancrée

### Le reranking — mesure avant d'adopter

Un cross-encodeur lit question et passage **ensemble** et juge leur pertinence directement, au lieu de comparer deux vecteurs calculés séparément. Plus précis, beaucoup plus lent — d'où le schéma en deux temps : rappel large (top 50), précision fine (top 5).

**Mais ne l'adopte pas par principe.** Mesure :

| | Recall@5 | Latence médiane |
|---|---|---|
| Hybride seul | | |
| Hybride + reranking | | |

Si le gain est marginal et la latence triple sur ta machine, **documente la décision de t'en passer**. Un choix mesuré et écarté vaut mieux qu'une brique ajoutée par mimétisme.

### Le prompt

```
Tu réponds uniquement à partir des passages fournis.

Règles :
- Si les passages ne contiennent pas l'information, réponds exactement :
  INFORMATION_ABSENTE
- Chaque affirmation doit être suivie de sa source : [doc:page]
- N'ajoute aucune connaissance extérieure, même si tu la crois vraie.
- Réponds dans la langue de la question.

Passages :
{passages}

Question : {question}
```

**Le marqueur `INFORMATION_ABSENTE`** donne un second signal d'abstention, indépendant du score de recherche. Tu les combineras au jour 7.

### Le *lost in the middle*

Les modèles accordent plus d'attention au début et à la fin du contexte qu'au milieu. Place les passages les mieux classés **aux extrémités** :

```python
def ordonner(passages: list) -> list:
    """1er et 2e aux extrémités, les moins pertinents au centre."""
    out = []
    for i, p in enumerate(passages):
        out.insert(len(out) // 2 if i % 2 else 0, p) if i else out.append(p)
    return out
```

Et **mesure l'effet** plutôt que de le supposer : compare l'ordre décroissant classique à cet ordre. Ça fait un paragraphe de plus dans tes décisions.

**Fini quand :** le système répond avec des citations vérifiables, et tu as mesuré l'apport du reranking et celui de l'ordonnancement.

---

# JOUR 7 — Abstention et calibration

**Le cœur du projet, et le cœur de ta thèse.**

## Les quatre cas — la grille à construire

| | Répondable | Non répondable |
|---|---|---|
| **A répondu** | ✅ correct / ❌ **faux** | ❌ **hallucination** |
| **S'est abstenu** | ⚠️ abstention excessive | ✅ abstention justifiée |

Les deux cases en gras sont celles qui comptent. En contexte juridique, la case « hallucination » est celle qui disqualifie un système.

## Le signal de confiance

Plusieurs candidats, à comparer :

```python
def signaux(resultats, reponse_llm) -> dict:
    return {
        "score_top1":    resultats[0].score,
        "marge_top1_2":  resultats[0].score - resultats[1].score,
        "moyenne_top3":  sum(r.score for r in resultats[:3]) / 3,
        "llm_refus":     reponse_llm.strip() == "INFORMATION_ABSENTE",
    }
```

La **marge** est souvent meilleure que le score brut : un score élevé partout signifie que le système ne discrimine pas.

## La calibration — ce qui distingue v2 de v1

En v1, ton seuil venait de l'observation. En v2, il est **appris et mesuré**.

```python
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

# dev / test séparés — sinon tu calibres sur ce que tu évalues
dev, test = train_test_split(questions, test_size=0.5, random_state=42,
                             stratify=[q["repondable"] for q in questions])

calibrateur = IsotonicRegression(out_of_bounds="clip")
calibrateur.fit(scores_dev, corrects_dev)   # score brut → probabilité
```

### L'ECE — la mesure de la calibration

```python
import numpy as np

def ece(probas, corrects, n_bins=10) -> float:
    """Expected Calibration Error : écart entre confiance annoncée et réussite réelle."""
    probas, corrects = np.asarray(probas), np.asarray(corrects)
    bords = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bords[:-1], bords[1:]):
        m = (probas > lo) & (probas <= hi)
        if m.sum() == 0:
            continue
        total += m.mean() * abs(corrects[m].mean() - probas[m].mean())
    return total
```

**Comment le lire :** un système qui annonce 80 % de confiance et a raison 80 % du temps est calibré. Les modèles de langage sont presque toujours **surconfiants** — ils annoncent 90 et ont raison 70.

Produis le **diagramme de fiabilité** : confiance annoncée en abscisse, taux de réussite réel en ordonnée. La diagonale est la perfection. C'est le graphique le plus parlant du projet.

### La courbe risque-couverture

Pour chaque seuil possible : quelle part des questions reçoit une réponse (couverture), et quel taux d'erreur parmi ces réponses (risque) ?

```python
def risque_couverture(probas, corrects):
    ordre = np.argsort(-np.asarray(probas))
    c, r = [], []
    for n in range(1, len(ordre) + 1):
        sel = ordre[:n]
        c.append(n / len(ordre))
        r.append(1 - np.mean(np.asarray(corrects)[sel]))
    return c, r
```

**C'est elle qui remplace « j'ai choisi 0,7 ».** Elle te permet de dire : *« à 85 % de couverture, le taux d'erreur est de 4 % ; en contexte juridique je choisis 60 % de couverture pour descendre à 1 % »*. Le seuil devient une décision argumentée en fonction du coût de l'erreur.

**Fini quand :** tu as le diagramme de fiabilité, la courbe risque-couverture, l'ECE avant et après calibration, et la grille des quatre cas remplie sur le jeu de test.

---

# JOUR 8 — Vérification d'attribution

**Objectif :** remplacer le « 88 % vérifié à la main » par une mesure automatique — et vérifier le vérificateur.

## La méthode

```
réponse générée
     │
[décomposition en affirmations élémentaires]   ← LLM
     │
pour chaque affirmation :
     │
[est-elle soutenue par les passages cités ?]   ← NLI ou LLM-juge
     │
faithfulness = affirmations soutenues / total
```

**La nuance qui compte :** une réponse peut citer une source sans être soutenue par elle. C'est l'erreur la plus pernicieuse, parce qu'elle a l'apparence de la rigueur. C'est précisément ce que cette étape attrape.

## Les deux implémentations

| | NLI local | LLM-juge |
|---|---|---|
| Modèle | `mDeBERTa-v3-xnli` (~560 Mo) | Gemini |
| Coût | RAM | appels API |
| Multilingue | oui | oui |
| À privilégier | si la RAM suit | sinon |

Mets le résultat en cache — sinon chaque relance de l'évaluation recoûte.

## Le test qui valide le vérificateur

C'est le réflexe que tu as déjà eu sur le pipeline avec le test SHAP synthétique. Même logique ici.

**Fabrique des cas dont tu connais la réponse :**

```python
CAS_TEMOINS = [
    # (passage, affirmation, soutenue ?)
    ("Le délai de recours est de quinze jours.",
     "Le délai de recours est de quinze jours.", True),

    ("Le délai de recours est de quinze jours.",
     "Le délai de recours est de trente jours.", False),      # contradiction

    ("Le délai de recours est de quinze jours.",
     "Le recours doit être motivé.", False),                   # non mentionné

    ("Le délai de recours est de quinze jours ouvrables.",
     "Le délai de recours est de quinze jours.", False),        # omission qui change le sens
]
```

Le dernier est le plus intéressant : « quinze jours » et « quinze jours ouvrables » ne sont pas la même chose, et un vérificateur faible laissera passer.

**Annote aussi 40 vraies réponses à la main**, et mesure l'accord entre ton jugement et celui du vérificateur automatique. Sans ça, ton taux de faithfulness mesure la complaisance d'un modèle envers un autre.

**Fini quand :** la faithfulness est calculée automatiquement, les cas témoins passent, et l'accord avec ton annotation manuelle est mesuré et documenté.

---

# JOUR 9 — Interface, API, observabilité

**Objectif :** quelque chose qu'un recruteur ou un jury peut ouvrir et essayer.

### API — FastAPI

```python
@app.post("/ask")
def ask(q: Question) -> Reponse:
    """
    Retourne soit une réponse avec ses sources et sa confiance,
    soit une abstention motivée.
    """
```

Le contrat de réponse :

```json
{
  "statut": "repondu",
  "reponse": "Le délai est de quinze jours à compter de la publication.",
  "confiance": 0.91,
  "sources": [
    {"doc": "Règlement des études 2026", "page": 12,
     "section": "Article 34", "extrait": "…"}
  ],
  "faithfulness": 1.0,
  "latence_ms": 1840
}
```

```json
{
  "statut": "abstention",
  "motif": "aucun passage au-dessus du seuil de confiance",
  "confiance": 0.23,
  "meilleurs_passages": ["…"],
  "latence_ms": 410
}
```

**L'abstention renvoie quand même les meilleurs passages.** L'utilisateur peut juger par lui-même. Un refus opaque est inutilisable ; un refus qui montre ce qu'il a trouvé est honnête.

### Interface — Streamlit

Trois éléments, pas plus : le champ de question, la réponse avec ses sources cliquables, et **l'indicateur de confiance affiché en clair**.

Montrer la confiance est un choix de conception. La plupart des assistants la cachent. La montrer, c'est assumer que le système est faillible — et c'est cohérent avec tout le projet.

### Observabilité

Une table `ops.requetes` : question, langue, statut, confiance, latence par étape, nombre de tokens, coût estimé, faithfulness.

Au bout de quelques jours d'usage réel, tu sauras : le taux d'abstention réel, la latence médiane, le coût par requête. Des chiffres que personne n'a sur un projet de portfolio.

**Fini quand :** l'API répond, l'interface tourne, et tu as posé 20 questions réelles dont tu as regardé les réponses une par une.

---

# JOUR 10 — CI, documentation, publication

Identique au jour 10 du pipeline, que tu as déjà fait. Les différences :

### Le README

**Les chiffres à annoncer** — tous mesurés, aucun arrondi flatteur :

| Mesure | À remplir |
|---|---|
| Corpus | N documents, M passages, X % en arabe |
| Jeu d'évaluation | ~180 questions dont Y non répondables |
| Recall@5 (hybride) | |
| Gain de la normalisation arabe sur BM25 | +Z points |
| ECE avant / après calibration | |
| Taux d'hallucination (réponse donnée sur non-répondable) | |
| Faithfulness moyenne | |
| Accord vérificateur / annotation manuelle | |
| Latence médiane | |

### Les graphiques

Trois, pas plus :
1. Le **diagramme de fiabilité** (calibration)
2. La **courbe risque-couverture**
3. Le **tableau morphologique** arabe

### La section « Décisions et compromis »

Écris-les **au fil de l'eau**, pas le jour 10. Les candidates :

> **RRF plutôt qu'une somme pondérée.** Les scores BM25 et cosinus ne sont pas sur la même échelle et ne sont pas comparables entre requêtes ; les rangs le sont. Coût : on perd l'information d'intensité du score.

> **25 % de questions non répondables.** Sans elles, l'abstention n'est pas mesurable : un système qui répond toujours obtient un score parfait. Coût : l'annotation est plus longue, et les métriques de recherche classiques ne s'appliquent pas à ce quart du jeu.

> **Découpage structurel plutôt que par taille fixe.** L'unité de citation en contexte réglementaire est l'article, pas la page. Coût : un parseur par type de document, et un repli nécessaire quand la structure n'est pas détectable.

> **Seuil calibré plutôt qu'empirique.** Un seuil choisi à l'œil ne se transfère pas à un autre corpus et ne permet pas d'arbitrer couverture contre risque. Coût : il faut un jeu de développement séparé, donc moins de données pour le test.

> **Reranking [adopté / écarté].** Gain mesuré de X points de Recall@5 pour une latence multipliée par Y. [Décision et raison.]

### Les limites à écrire noir sur blanc

- Corpus de N documents : les chiffres ne se généralisent pas à un corpus de 100 000.
- Jeu annoté par une seule personne (sauf les 20 questions à double annotation) — biais possible.
- Le vérificateur d'attribution est lui-même un modèle, avec son propre taux d'erreur, que je mesure et documente.
- Les documents scannés ont une qualité d'OCR dégradée en arabe.

**Fini quand :** le dépôt est public, la CI verte, le README lisible en 90 secondes, et tu as tout vérifié déconnecté.

---

# PARTIE 3 — LES PIÈGES À CONNAÎTRE

**Le corpus qui bouge.** Ajouter trois documents après une mesure invalide cette mesure. Verrouille au jour 2, versionne par hash.

**Les préfixes E5 oubliés.** Pas d'erreur, juste des scores médiocres inexpliqués. Teste-le.

**Calibrer sur le jeu de test.** Erreur classique : ton ECE sera excellent et faux. Dev et test séparés, point.

**Annoter en regardant les sorties du système.** Tu écriras des questions qu'il sait traiter. Les questions d'abord, le système après.

**Mesurer le Recall sur les non-répondables.** Il n'y a rien à retrouver : `nan`, pas zéro. Un zéro fausserait la moyenne.

**Oublier le cache.** Sans lui, relancer l'évaluation coûte du temps et de l'argent — et tu finiras par ne plus la relancer, ce qui tue le projet.

**Le jeu trop facile.** Si ton Recall@5 dépasse 0,95 dès le premier essai, tes questions reprennent probablement les mots exacts des documents. Reformule-les.

---

# PARTIE 4 — CRITÈRES DE FIN

- [ ] Corpus versionné, manifeste présent, documents hors dépôt
- [ ] ~180 questions annotées, dont ≥ 25 % non répondables
- [ ] Guide d'annotation écrit, accord inter-annotateur mesuré sur 20 questions
- [ ] Trois stratégies comparées, tableau FR/AR séparé
- [ ] Expérience morphologique arabe : les 4 configurations mesurées
- [ ] Seuil calibré, ECE avant/après, diagramme de fiabilité
- [ ] Courbe risque-couverture produite
- [ ] Grille des 4 cas remplie
- [ ] Vérification d'attribution automatisée **et validée** contre annotation manuelle
- [ ] API + interface fonctionnelles
- [ ] Tests, CI verte, MLflow
- [ ] README avec schéma, chiffres mesurés, décisions, limites
- [ ] Dépôt public, lien sur le CV
- [ ] Tu peux expliquer chaque choix sans relire le code

---

# PARTIE 5 — CE QUE ÇA DONNE SUR LE CV

À remplacer uniquement quand le projet tourne :

> **Assistant RAG — recherche sémantique fiable sur corpus institutionnel bilingue** — *[github.com/...]*
> - Assistant conversationnel sur N documents institutionnels (FR/AR), avec citation systématique et vérification automatique de l'attribution des réponses à leurs sources.
> - Pipeline complet : extraction PDF/DOCX/OCR, normalisation morphologique arabe, découpage structurel, embeddings multilingues, indexation vectorielle pgvector et lexicale BM25.
> - Évaluation sur un jeu annoté de 180 questions dont 25 % sans réponse dans le corpus : comparaison de trois stratégies de recherche (Recall@5 de X en hybride), gain de +Z points sur l'arabe par normalisation morphologique.
> - **Abstention calibrée** (régression isotonique, ECE de X, courbe risque-couverture) et détection d'hallucinations : Y % de réponses correctement sourcées, vérificateur validé contre annotation manuelle.
> - **Technologies :** Python, LangChain, Sentence-Transformers, PostgreSQL/pgvector, FastAPI, Streamlit, MLflow, Docker.

**Les mots qui comptent pour un recruteur IA en 2026 :** *abstention calibrée*, *vérification d'attribution*, *jeu annoté avec non-répondables*. Presque personne ne les a sur un CV junior.

---

# PARTIE 6 — LE PONT AVEC TA THÈSE

Ce que tu construis ici recouvre les quatre contributions de ta première année :

| Contribution de thèse | Ce que le projet produit |
|---|---|
| Cadre d'évaluation de l'abstention | la grille des 4 cas + la courbe risque-couverture |
| Jeu annoté avec questions non répondables | `eval/questions.jsonl` et son protocole |
| Effet de la morphologie arabe sur le retrieval | l'expérience des 4 configurations |
| Système de référence reproductible | le dépôt lui-même |

**En clair : tu arrives à ta première réunion avec Pr. Boudchiche avec un prototype fonctionnel et des mesures, pas avec des intentions.** C'est une position très inhabituelle pour un doctorant de première année.

Et la question à lui poser, celle qui montre que tu as lu ses travaux :

> « J'ai mesuré le gain de la normalisation morphologique sur la branche lexicale : +Z points de Recall@5 sur l'arabe avec une racinisation légère. Est-ce qu'Alkhalil Morpho Sys, avec sa désambiguïsation contextuelle, irait plus loin sur ce type de corpus ? »
