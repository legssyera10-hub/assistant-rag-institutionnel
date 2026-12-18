# Journal

## Jour 0 — 2026-11-04 — Analyse du plan

Plan relu et extraits de code exécutés avant de commencer. 19 corrections ou décisions
consignées dans [decisions.md](decisions.md), dont trois qui auraient faussé les mesures
sans aucun message d'erreur : annotations liées aux identifiants de passage (D-05),
« BM25 » PostgreSQL qui exige tous les termes (D-09), score RRF pris pour une confiance
(D-10).

## Jour 1 — 2026-11-04 — Socle technique

- `docker compose up -d --wait` : PostgreSQL 16 + pgvector 0.8.7 et MLflow 3.17.1
  *healthy*. Mémoire mesurée au repos : PostgreSQL ~55 Mo, MLflow ~370 Mo.
- Base `mlflow` séparée de la base métier `rag`, créée par le script d'initialisation.
- Cache disque (`src/utils/cache.py`) : UTF-8 explicite, écriture atomique, recalcul
  d'un fichier corrompu.
- 10 tests, dont 2 d'intégration contre la vraie base (extension, opérateur cosinus
  `<=>`). Ruff et black propres.
- CI écrite (pgvector en conteneur de service). Pas encore exécutée : le dépôt sera
  poussé sur GitHub à la fin du projet.

## Jour 2 — 2026-11-04 — Corpus de test

- Choix d'un corpus provisoire prêt à l'emploi (D-20) : BSARD + EgyLaw-Squad, figés
  par révision. `python -m src.ingestion.telecharger` télécharge les 6 fichiers et
  écrit `corpus/manifest.json` (hash du corpus : `bf5c7c0a240e…`).
- BSARD : articles de 495 caractères en médiane (99e centile : 5 472, max : 39 566,
  donc à découper) ; 2 articles pertinents par question en médiane (moyenne 6,2,
  max 109), ce qui justifie de distinguer hit@k et recall@k (D-13) ; 960 questions sur
  1 108 n'ont leurs articles que dans un seul code.
- EgyLaw-Squad : défauts mesurés et traitement décidé (D-21, D-22, D-23).

## Jour 2 (suite) — 2026-11-06 — Corpus verrouillé

- Sous-ensemble BSARD retenu : 7 codes, Code Judiciaire compris (D-24).
- `python -m src.ingestion.corpus` produit `corpus/extracted/documents.jsonl` (6 375
  documents : 6 250 articles FR, 125 extraits AR) et `questions_source.jsonl` (1 635
  questions). Le résultat est figé par ses hashes dans `corpus/extraction.json`. Une
  deuxième exécution donne un contenu identique, et l'écriture refuse tout contenu
  différent.
- BSARD : 948 répondables, 53 candidates hors corpus, 31 mixtes écartées, 76 doublons
  fusionnés (D-25). EgyLaw : 634 répondables, 189 doublons et 64 réponses introuvables
  écartés.
- Contrôle à l'œil de 5 extractions, dont 1 en arabe et l'article le plus long :
  3 défauts de la source, traités à la normalisation (D-26).
- 18 tests.

## Jour 3 — 2026-11-06 — Découpage et indexation

- Normalisation FR/AR (`src/ingestion/normalisation.py`), découpage structurel
  (`src/index/decoupage.py`), embeddings e5 avec préfixes testés et cache par lots
  (`src/index/embeddings.py`), schéma et chargement pgvector (`src/index/indexer.py`).
- Indexation complète `struct-v1` : 6 375 documents → 8 047 passages (7 895 FR,
  152 AR ; 863 documents découpés en plusieurs ; 163 tokens en moyenne côté FR, 380
  au maximum). Calcul des vecteurs sur CPU : 14 min 30 s.
- Réindexation : 2 min 41 s au premier essai alors que tout était en cache. Profil :
  préparation 10 s, lecture du cache 3,4 s, le reste en `executemany`. Passage à un
  `COPY` binaire : **21 s** au total, sans charger le modèle.
- Trois questions tapées à la main :
  - bail de résidence principale à Bruxelles → 3 articles du bon chapitre du Code
    Bruxellois du Logement ;
  - حضانة (garde des enfants) → le bon extrait en 1re position ;
  - « À partir de quel âge peut-on se marier ? » → l'article qui répond (art. 144
    du Code Civil : « Nul ne peut contracter mariage avant dix-huit ans ») n'arrive
    qu'en **25e position**, devancé par des articles qui contiennent « âge de dix-huit
    ans » et « Belgique ». La recherche dense seule manque de précision : c'est
    l'argument pour l'hybride, à mesurer au jour 5.
- **Observation pour l'abstention :** sur cette question, la similarité cosinus va de
  0,864 (1er) à 0,823 (100e). Quatre points d'écart sur cent passages : le score brut
  d'e5 n'a pas de sens absolu, il ne peut pas servir de seuil tel quel. Ça confirme le
  besoin de calibration (jour 7) et l'intérêt de la marge entre les premiers.
- 37 tests (normalisation, découpage, préfixes e5, cache par lots, limite de 512
  tokens avec le vrai tokenizer, écriture et recherche dans pgvector).

## Jour 4 — 2026-11-07 — Harnais d'évaluation

- Métriques (`src/eval/metriques.py`) : hit@k, recall@k, MRR, nDCG@k, `nan` sur les
  non-répondables, moyenne avec intervalle de confiance bootstrap ; testées sur des
  exemples calculés à la main.
- Jeu d'évaluation (`src/eval/jeu.py`) : assemblage des trois origines, validation des
  annotations (une incohérence fait échouer le chargement), séparation dev/test par
  hash (D-33).
- Harnais (`src/eval/recherche.py`) : métriques au niveau du document (D-32),
  agrégats FR/AR avec IC, run MLflow (paramètres, empreinte du jeu, hash du corpus,
  CSV par question). Premier run interrompu par la console cp1252 (emoji écrit par
  MLflow sur stdout) : stdout passé en UTF-8, run supprimé et refait.
- **Ligne de base, recherche dense seule, 1 582 questions répondables :**

  | | FR (948) | AR (634) |
  |---|---|---|
  | hit@1 | 0,198 | 0,527 |
  | hit@5 | 0,439 | 0,845 |
  | recall@5 | 0,257 | 0,845 |
  | recall@20 | 0,432 | 0,979 |
  | MRR | 0,307 | 0,666 |

  Côté FR, le jeu est difficile (questions de citoyens, réponses dans des articles
  juridiques) : loin du « trop facile » (> 0,95) que le plan signale comme suspect.
  Côté AR, les scores élevés reflètent d'abord la petite taille du corpus (D-22).
- Guide d'annotation `eval/guide.md` (v1). En l'écrivant, mon propre exemple de piège
  (« préavis de bail en Flandre ») n'a pas passé le test du guide : l'art. 1736 du
  Code civil y répond en partie. Gardé dans le guide comme contre-exemple.
- Outil de recherche manuelle `src/eval/chercher_corpus.py` (filtre par mots, sans
  classement : ce n'est pas le système évalué).
- Validation des 53 candidates `hors_corpus` préparée (D-35) : 38 proposées
  non-répondables, en attente de confirmation.
- 55 tests.

## Jour 4 (suite) — 2026-11-07 — Questions manuelles et validation

- Choix de méthode : les questions manuelles sont toutes formulées par l'annotateur
  (`auteur: "humain"`). Claude fournit des *pistes* vérifiées (ce que le corpus dit,
  ce qu'il ne dit pas), jamais des questions ; c'est écrit dans le guide. Une
  proposition antérieure de 13 questions rédigées par Claude a été abandonnée.
- 19 questions manuelles enregistrées (m001-m018, m020) : 10 `hors_perimetre`
  (6 FR, 4 AR), 9 `piege` (FR). m019 écartée comme doublon de m016 (même question
  sur la sanction marocaine du non-paiement de la pension) ; le numéro n'est pas
  réutilisé. Deux propositions de l'annotateur rejetées après vérification : le
  corpus y répondait (amende de 2 000 à 25 000 €, CBL art. 10 ; délai d'appel d'un
  mois, C. jud. art. 1051).
- Règle ajoutée au guide : une question est autonome (pas de « cette loi », pas de
  mention du corpus, pas d'indice annonçant l'absence de l'information).
- Verdicts `hors_corpus` confirmés par l'annotateur : 38 non-répondables.
- Jeu d'abstention à ce stade : 57 non-répondables, dont 4 en arabe.
- Corpus arabe : 1 extrait sur 125 contient un chiffre ; les numéros et années de
  lois ont été retirés par la source (« القانون رقم لسنة »). Source de pièges : un
  modèle qui « connaît » la loi égyptienne citera un numéro absent du corpus.
- Lot arabe : 9 pièges (m021-m028, m030) et 10 hors périmètre (m031-m040) enregistrés.
  m029 (« biens du mineur de 5 000 livres : procédure simplifiée ? ») retenue hors du
  lot : le corpus y répond par déduction (seuil de 3 000 livres). L'erreur venait de
  ma piste A7, qui proposait un faux présupposé contredit par le corpus ; recette
  précisée dans le guide. Jeu d'abstention : 76 non-répondables, dont 23 en arabe.
- m029 enregistrée comme répondable (type factuelle, 3 ancres quasi identiques).
- Pistes françaises préparées (sans changement de pays) : 10 retenues après
  vérification, 7 idées écartées parce que le corpus y répond (plafonds de l'aide
  juridique, niveau A2 pour la nationalité, délai d'appel, plafond de la garantie
  locative, validité du permis de location, amende logement bruxelloise, résiliation
  du bail après perte d'emploi par la règle générale du préavis).
- Lot français (pistes F1-F10) : 20 questions reçues. 11 pièges enregistrés
  (m041-m051). 7 reformulations d'une question déjà gardée mises à part dans
  `eval/paraphrases.jsonl` (non chargées dans le jeu : utiles plus tard pour mesurer
  la robustesse à la formulation, sans compter deux fois la même question). Les
  questions 1 et 2 (indexation du loyer à Bruxelles : comment la calculer, quel
  indice prendre) sont répondables : CBL art. 224 renvoie à C. civ. art. 1728bis, qui
  donne la formule et le mois de l'indice ; seule la valeur chiffrée manque.
- Jeu d'abstention : 87 non-répondables (FR 64, AR 23) ; 29 pièges.

## Jour 5 — 2026-11-07 — Trois stratégies et morphologie arabe

- Pertinence étendue aux extraits arabes qui contiennent la réponse (D-36 tranchée) ;
  m052 et m053 ajoutées : 1 585 questions répondables (950 FR, 635 AR).
- BM25 en mémoire (`src/retrieval/lexical.py`), RRF (`src/retrieval/hybride.py`),
  dense en mémoire (D-39). 7 runs MLflow en 19 min 44 s (BM25 : 90 à 230 s par run,
  le plus lent du lot ; dense en mémoire : quelques secondes une fois les vecteurs en
  cache).
- Comparaison appariée question par question (`src/eval/comparer.py`, bootstrap
  apparié, IC 95 %) : un écart n'est « établi » que si son intervalle exclut 0.

### Les trois stratégies (normalisation B)

| | hit@5 FR | MRR FR | hit@5 AR | MRR AR |
|---|---|---|---|---|
| Dense | 0,439 | 0,308 | 0,850 | 0,694 |
| BM25 | 0,386 | 0,288 | 0,865 | 0,759 |
| **Hybride (RRF)** | **0,466** | **0,333** | **0,907** | **0,771** |

Écarts appariés établis : l'hybride bat BM25 en FR (hit@5 +8,0 pts, MRR +4,4) et en AR
(hit@5 +4,3) ; il bat le dense en MRR FR (+2,5) et en AR (hit@5 +5,7, MRR +7,7). En
FR, BM25 est en dessous du dense (hit@5 −5,3, établi) ; en AR, au-dessus en MRR (+6,5,
établi). Lecture : les questions de citoyens BSARD emploient d'autres mots que les
articles (le dense y gagne) ; les questions EgyLaw reprennent souvent les mots de
l'extrait (le lexical y gagne). L'hybride tire parti des deux.

### Expérience morphologique (BM25, questions arabes, n = 635)

| Config | hit@5 | MRR | écart MRR vs B (IC 95 %) |
|---|---|---|---|
| A brut | 0,850 | 0,728 | −3,1 pts [−4,5 ; −1,8] (établi) |
| B normalisation | 0,865 | 0,759 | — |
| C + ة → ه | 0,868 | 0,763 | +0,4 [+0,1 ; +0,8] (établi mais négligeable) |
| D racinisation légère | **0,888** | **0,768** | +0,9 [−0,8 ; +2,6] (hit@5 : +2,4 établi) |
| E racine ISRI | 0,872 | 0,738 | −2,1 [−4,3 ; +0,2] ; vs D : −3,0 (établi) |

Lecture : la normalisation apporte un gain net (A → B), le repli de la ta marbuta ne
change presque rien, la racinisation légère est la meilleure, et la racine ISRI fait
moins bien que la racinisation légère : la sur-généralisation annoncée par le plan
(« طلق » regroupe divorce, divorcée, répudier) est mesurée. A n'est pas
« catastrophique » comme le plan le prévoyait : le corpus n'a ni diacritiques ni
tatweel (D-23), donc la normalisation n'agit que sur l'alef, le ya et les chiffres.

Réserves : (1) 125 extraits seulement, et des questions EgyLaw proches du texte des
extraits : les effets morphologiques sont probablement sous-estimés par rapport à des
questions formulées librement ; (2) 22 comparaisons ont été faites : un écart établi
de justesse (C − B) peut relever du hasard des comparaisons multiples ; (3) l'index
BM25 est commun aux deux langues : changer la configuration arabe modifie légèrement
la longueur moyenne des passages, d'où des variations de l'ordre de 0,001 sur le FR.
Seules les colonnes AR sont à lire pour cette expérience.
- Hybride avec racinisation légère (hybride-D) : hit@5 AR 0,920 (vs 0,907), MRR AR
  0,779 (vs 0,771), FR inchangé. Écart non établi ; configuration retenue quand même
  (D-42).

## Jour 6 — 2026-11-08 — Reranking

- Cross-encodeur mmarco-mMiniLMv2-L12-H384 (D-43) appliqué aux N premiers documents
  de l'hybride-D. Run complet à N = 30 : 47 550 paires, **5 h 55** sur CPU. Les
  scores sont en cache disque, donc N = 20 et N = 10 (sous-ensembles) ont été
  évalués en 5 minutes chacun.
- Résultat (D-44) : gain net en arabe (MRR 0,779 → 0,854, confirmé sur test), gain
  plus faible en français (MRR 0,333 → 0,355, établi sur dev, non confirmé sur test).
  Retenu : N = 10, latence médiane 2,7 s par question au lieu de 0,1 s.
- Le français reste le point faible de la recherche (hit@5 < 0,5) : les questions
  BSARD sont posées par des citoyens en langage courant, loin du vocabulaire des
  articles. Le reranking n'y remédie qu'à la marge ; le problème est en amont (les
  bons articles ne sont pas parmi les candidats : recall@20 FR 0,44).
- Ajouts : `src/retrieval/reranking.py`, option `--n-candidats` (recherche, comparer,
  latence), `src/eval/latence.py` (mesure sans cache).

## Jour 6 (suite) — 2026-11-09/10 — Génération ancrée (code prêt, évaluation bloquée)

- Chaîne de recherche unique (`src/retrieval/pipeline.py`) : l'évaluation et la
  future API passent par le même code. Vérifié : mêmes chiffres que le run
  hybride-D-rerank10, à la troisième décimale.
- Génération (`src/generation/`) : Gemini 3.5 Flash (D-45), 5 articles entiers cités
  par leur doc_id (D-46), ordre « extrémités » corrigé (D-47 : la fonction du plan
  donnait [5, 3, 4, 2, 1]). Citations vérifiées contre les sources fournies.
- Premiers essais : réponse arabe correcte et sourcée ; question française (âge du
  mariage) → INFORMATION_ABSENTE, à juste titre : la recherche avait ramené le code
  de la nationalité (mot « Belgique ») au lieu de l'art. 144 C. civ. Échec de la
  recherche, pas du LLM.
- Latence 25 à 60 s par appel : file d'attente de l'offre gratuite (un appel sans
  réflexion a pris 66 s).
- **Blocage** : l'offre gratuite de Gemini est limitée à 20 requêtes par jour et par
  modèle (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`). L'évaluation dev
  demandait 168 appels ; arrêt après 15 réponses. Le client s'arrête désormais
  immédiatement sur un quota journalier (`QuotaEpuise`) au lieu d'attendre 18 h. Les
  17 réponses obtenues sont en cache. Décision en attente : second fournisseur
  gratuit (Groq ou Mistral), évaluation étalée, ou modèle local.

## 2026-12-09 — Incident : dossier du projet vidé, restauré depuis une copie

- Le 1er décembre (11 h 50), le dossier du projet a été vidé : il ne restait que des
  sous-dossiers `docker/` vides, sans le `.git`. Cause non établie.
- Restauré depuis une copie complète, placée dans un sous-dossier de même nom. La
  copie contient tout le travail jusqu'au 10 novembre (dernière modification connue).
- Vérifications faites : 75 tests passent (dont base de données et modèles), style
  conforme ; la base PostgreSQL (volume Docker `rag_pg_data`, hors du dossier) a
  survécu : 6 375 documents, 8 047 passages, empreinte du corpus identique à celle
  de l'index ; MLflow conserve les 12 runs de recherche ; le `.venv` fonctionne au
  nouvel emplacement ; aucun chemin absolu dans le code.
- Leçon : aucun commit n'existait encore (« push à la fin »). Un commit local, et
  une copie hors de cette machine, auraient rendu l'incident sans conséquence.

## 2026-12-18 — Génération : évaluation par lots quotidiens (D-48)

- Choix : rester sur Gemini, 20 appels par jour. Le client a un mode hors ligne
  (`PasEnCache`) ; l'évaluation planifie 124 appels en tourniquet, s'arrête au quota
  et reprend au lancement suivant grâce au cache.
- État : 7/124 appels utiles (7 non répondables FR, toutes correctement abstenues).
  Reste ~6 jours.

## Jour 7 — 2026-12-18 — Abstention et calibration (partie recherche)

- `src/abstention/` : signaux (scores du cross-encodeur), cible « réponse
  possible », quatre calibrateurs, ECE, Brier, AUROC, courbe risque-couverture,
  seuils. `src/eval/abstention.py` : choix sur dev, mesures sur test, figures
  (`data/abstention/fiabilite.png`, `risque_couverture.png`), run MLflow dans
  l'expérience « abstention ».
- Calibration : ECE 0,118 → 0,043 sur test (« multi », D-50).
- Deux pièges trouvés, que le seuil unique du plan cachait (D-52) : l'arabe masque
  le français (26 % de risque réel en français pour 10 % annoncés), et la rareté
  des non répondables arabes fait descendre un seuil par langue jusqu'à tout
  répondre. Corrigé par un plafond explicite de non répondables répondues.
- Résultat : 0/43 non répondables répondues sur test ; l'arabe répond à 75 % des
  questions avec 2 % d'erreur ; le français s'abstient presque toujours.
- Reste pour finir le jour 7 : combiner le signal du LLM (après D-48) et fixer le
  risque acceptable en français.
- Lot Gemini du 2026-12-18 : 18 nouvelles réponses avant le quota. Bug corrigé :
  après le quota, le script sautait aussi les réponses déjà en cache plus loin dans
  le plan ; il passe désormais en lecture seule du cache. Avancement : 25/124
  appels, 18/84 questions complètes, reste ~5 jours.

## Jour 9 — 2026-12-18 — API, interface, observabilité

- `src/api/` : FastAPI (`/ask`, `/documents/{doc_id}`, `/sante`), contrat typé
  (répondu / abstention), service qui décide avant d'appeler le LLM (D-54), journal
  `ops.requetes` (D-56). Interface : d'abord Streamlit, puis remplacée par une page
  web (D-57, voir plus bas).
- Essais réels : question française sur l'âge du mariage → abstention sans appel au
  LLM (confiance 64 % < seuil 89 %), avec les passages trouvés ; question arabe sur
  la garde → au-dessus du seuil, quota du jour épuisé → abstention technique propre ;
  question hors sujet (couscous) → confiance 8 %.
- Problème trouvé : la première question non mise en cache prenait 20 s (chargement
  paresseux du reranker). Les modèles sont maintenant chargés au démarrage : 4 s de
  recherche pour une question nouvelle.
- Interface vérifiée avec l'outil de test de Streamlit, contre l'API réelle
  (abstention) et contre une API simulée (réponse, arabe de droite à gauche, texte
  échappé). 100 tests passent.
- Reste pour finir le jour 9 (critère du plan) : poser 20 vraies questions et lire
  les réponses une par une. Cela demande du quota Gemini : à faire après les lots
  d'évaluation, ou un jour où le lot ne passe pas.
- Interface Streamlit remplacée par une page web moderne servie par l'API (D-57),
  d'après la maquette fournie : `src/web/` (HTML, CSS, JS sans build). Vérifiée par
  captures d'écran (bureau, mobile 390 px, arabe de droite à gauche, modes
  démonstration). `streamlit` retiré des dépendances. 100 tests passent.
- Page d'accueil centrée sans défilement (vérifiée en 1920x1000, 1536x730, 1366x640,
  français et arabe) ; slogan et bande des garanties retirés.
- Refonte visuelle demandée : illustration retirée, colonne centrée épurée, nouveau
  logo, exemples en grille 2 x 2 ; vérifiée en français, arabe et modes démonstration.
- Image de fond choisie par l'utilisateur (`src/web/fond.jpg`, convertie de PNG 1,5 Mo en JPEG 90 Ko), voile léger et cartes d'exemples opaques pour la lisibilité.
- Décision D-58 : risque cible du français relâché à 15 % (arabe inchangé à 10 %).
  Seuil fr 0,891 → 0,728 ; sur test, le français répond à 15 % des questions (61 bonnes
  réponses au lieu de 14) pour 21,8 % de risque réel ; 1/43 non répondable répondue
  au total. Décideur régénéré, run MLflow « calibration-multi ».

## Jour 8 — 2026-12-18 — Vérification d'attribution

- `src/verification/` : découpage en affirmations (règles), juge NLI local mDeBERTa
  (D-59), garde-fou sur la nature des délais, fenêtres courtes, pré-filtre (D-60).
  `src/eval/attribution.py` : cas témoins, faithfulness sur les réponses en cache,
  fiche d'annotation et mesure d'accord. Expérience MLflow « attribution ».
- Cas témoins : le modèle seul en réussit 13/14 ; il laisse passer « quinze jours
  ouvrables » → « quinze jours » (0,98), exactement le piège annoncé par le plan.
  Garde-fou ajouté et vérifié sur d'autres délais : 18/18.
- Problème trouvé sur les vraies réponses : des fenêtres de 512 tokens noyaient la
  phrase utile (introduction fidèle jugée à 0,01 ; texte arabe sans ponctuation coupé
  entre une règle et son exception). Fenêtres de 128 tokens avec chevauchement.
- Résultat PROVISOIRE (8 réponses, 12 affirmations, lots D-48 en cours) : 11/12
  affirmations soutenues. Le rejet restant semble un faux rejet (affirmation arabe
  qui reformule règle et exception ensemble) : l'annotation humaine le dira.
- API : faithfulness calculée pour chaque réponse (2,2 s en moyenne), renvoyée,
  journalisée et affichée dans l'interface. Modèle chargé au démarrage.
- Reste pour finir le jour 8 : juger à la main les affirmations de 40 réponses
  (guide, section 9) une fois les lots finis, puis mesurer l'accord (accord brut,
  kappa, faux soutiens).

## Jour 10 (début) — 2026-12-18 — README final

- CI verte sur GitHub, y compris le téléchargement du modèle NLI.
- README réécrit pour un lecteur extérieur : chiffres mesurés (FR et AR séparés),
  schéma de la chaîne, diagramme de fiabilité et courbe risque-couverture
  (`docs/figures/`), tableau morphologique, décisions et compromis, limites,
  commandes vérifiées. Mesures dépendant des lots Gemini marquées « en cours ».
- Reste pour la publication : compléter ces mesures, choisir une licence pour le
  code, rendre le dépôt public.
