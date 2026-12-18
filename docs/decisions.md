# Décisions et compromis

Registre tenu au fil de l'eau. Chaque entrée : la décision, la raison, le coût.
Plan de départ : [plan-initial.md](plan-initial.md). Les entrées D-01 à D-15 corrigent
ce plan après analyse, avant la première ligne de code.

## Cadrage

**D-01 — Première version, mesurée contre des lignes de base.** Pas de « v1 » à
reproduire : les références sont la recherche lexicale seule et la recherche dense
seule, mesurées sur le même jeu d'évaluation.

**D-02 — Python 3.12, partout.** Local (venv), CI, image MLflow. 3.13 est installé mais
encore mal couvert par une partie de l'écosystème ML ; 3.11 n'est pas installé.

**D-03 — Ports hôtes 5433 (PostgreSQL) et 5001 (MLflow).** 5432 et 5000 sont occupés
par jobmarket-ma. Les deux projets peuvent tourner ensemble, mais pas confortablement
en mémoire : voir D-04.

**D-04 — Les modèles tournent côté Windows, pas dans Docker.** La VM WSL est bornée à
4,5 Go (`.wslconfig`). Docker n'héberge que PostgreSQL (~55 Mo au repos) et MLflow
(~370 Mo, jobs serveur désactivés). e5, le NLI et un éventuel reranker sont chargés par
le venv Windows, un à la fois.

## Corpus et annotation

**D-05 — Annotation sur ancre stable, pas sur identifiant de passage.** Le plan
annotait `passages_pertinents: ["p_4f2a1c"]`, avec un identifiant égal au hash de
(document, position). Mais changer le découpage change les identifiants, et le
jour 5 compare justement deux découpages : les annotations ne survivraient pas.
L'annotation désigne donc (document, page, extrait littéral de la réponse). Un passage
est pertinent s'il contient l'extrait. *Coût :* une étape de résolution
ancre → passages, à tester.

**D-06 — Au moins 40 questions en arabe (plan : ~18).** Avec 18 questions, le
Recall@5 ne peut bouger que par pas de 5,5 points : les configurations B, C et D de
l'expérience morphologique ne seraient pas distinguables. Toutes les comparaisons sont
rapportées avec un intervalle de confiance bootstrap. *Coût :* plus d'annotation.

**D-07 — Proportion de non-répondables : 25 %.** Le plan donnait 30 % en partie 0 et
25 % au jour 4 ; on retient 25 %, dont au moins 15 pièges.

**D-08 — Double annotation : limite assumée.** L'annotation est faite par l'auteur,
avec l'aide de Claude (reformulation, contrôle du format). Les questions sont écrites
**par l'auteur**, sans regarder les sorties du système. Un accord auteur–Claude n'est
pas un accord inter-annotateurs humains : s'il est mesuré, il est nommé comme tel. Un
second annotateur humain sera recherché pour les 20 questions de contrôle.

## Recherche

**D-09 — Vrai BM25 en Python, pas `ts_rank_cd`.** `ts_rank_cd` n'est pas BM25 (pas de
saturation de fréquence ni de normalisation par longueur), et `plainto_tsquery` impose
la présence de *tous* les termes de la question, mots vides compris en configuration
`simple`. Une question en langage naturel ne trouverait presque rien. BM25 en mémoire
(5 000 passages environ, quelques Mo) permet aussi de construire les 4 configurations
morphologiques sans toucher la base. *Coût :* l'index lexical est reconstruit au
démarrage, en quelques secondes.

**D-10 — Le score RRF n'est pas un signal de confiance.** Il ne dépend que des rangs
(≈ 1/61 + 1/61 pour un passage premier des deux listes, quelle que soit la question).
La confiance vient du cosinus dense ou du score du reranker.

**D-11 — Longueur de passage mesurée avec le tokenizer d'e5.** e5 tronque à 512 tokens
sans le signaler, et l'arabe produit plus de tokens que le français. Un test vérifie
que chaque passage, préfixe `passage: ` compris, tient dans la limite.

**D-12 — Ordonnancement « lost in the middle » corrigé.** La fonction du plan, testée,
transforme `[p1..p5]` en `[p5, p3, p4, p2, p1]` : le moins pertinent passe en tête.
Version retenue : `r[0::2] + r[1::2][::-1]`, qui donne `[p1, p3, p5, p4, p2]`.

## Métriques

**D-13 — `nan` sur les non-répondables pour toutes les métriques de recherche.** Le
MRR du plan renvoyait 0, ce qui faussait la moyenne. Le plan appelait aussi « Recall »
un taux de succès : on calcule `hit@k` et `recall@k` séparément, plus nDCG.

**D-14 — La justesse d'une réponse est une étiquette à part entière.** La grille des
4 cas et la calibration ont besoin de savoir si une réponse est *correcte*, ce que la
faithfulness ne dit pas. On ajoute un juge de justesse (réponse comparée à
`reponse_ref`), validé contre une annotation manuelle comme le vérificateur
d'attribution.

**D-15 — L'abstention se décide en deux étages.** Le plan plaçait la décision avant la
génération, mais utilisait le signal `llm_refus`, qui n'existe qu'après. Étage 1 :
filtre sur le score de recherche, avant génération (économise un appel). Étage 2 :
combinaison calibrée des signaux de recherche et du refus du LLM. Calibration isotonique
**et** de Platt comparées : 90 questions de développement, c'est peu pour l'isotonique.
L'ECE inclut la probabilité 0 dans le premier intervalle (le plan l'ignorait).

## Génération et vérification

**D-16 — LLM gratuit, interchangeable.** Génération par l'API Gemini, offre gratuite
(Google AI Studio). Une interface fournisseur unique permet de changer de modèle sans
toucher au reste. Chaque appel passe par le cache disque : une relance de l'évaluation
ne coûte rien et ne consomme pas le quota gratuit. *Coût :* offre gratuite = quotas par
minute et par jour, et données susceptibles d'être utilisées par Google, ce qui est
acceptable pour des textes publics. Un ralentisseur de débit est nécessaire.

**D-17 — Le juge n'est pas le générateur.** Faire juger les réponses de Gemini par
Gemini favorise ses propres sorties. Vérification d'attribution : NLI local
(mDeBERTa-xnli) en priorité, sinon un LLM d'un autre fournisseur.

## Infrastructure

**D-18 — Cache disque UTF-8 et écritures atomiques.** Sous Windows, l'encodage par
défaut est cp1252 (vérifié) : le cache du plan aurait échoué sur le premier texte
arabe. Écriture dans un fichier temporaire puis `os.replace`, pour qu'une interruption
ne laisse jamais de JSON tronqué.

**D-19 — Tests d'intégration contre un vrai pgvector, y compris en CI.** Conteneur de
service dans GitHub Actions, initialisé par le même script SQL qu'en local. En CI, une
base injoignable fait échouer le test au lieu de le sauter.

## Corpus de test (jour 2)

**D-20 — Corpus provisoire : BSARD (FR) + EgyLaw-Squad (AR).** Aucun jeu public n'est
à la fois institutionnel, bilingue et annoté. BSARD : 22 633 articles de loi belges,
1 108 questions de citoyens annotées par des juristes (CC BY-NC-SA 4.0). EgyLaw-Squad :
questions-réponses sur le statut personnel égyptien (MIT). Les deux sont figés à une
révision du Hub (`src/ingestion/sources.py`). Ils seront remplacés par le corpus
institutionnel définitif ; le chargement passe par des adaptateurs de source pour que
ce remplacement ne touche que l'ingestion. *Coût :* pas de PDF ni d'OCR à extraire
(reporté au corpus définitif), pas de questions translingues (juridictions
différentes), droit belge daté de mai 2021.

**D-21 — Défauts d'EgyLaw-Squad, constatés et corrigés à l'ingestion.** Mesuré sur les
887 lignes : `answer_start` n'est juste que dans 76 cas (on recalcule la position
nous-mêmes) ; 205 doublons, soit 682 paires (question, contexte) uniques ; la réponse se
retrouve telle quelle dans son contexte dans 793 cas, 822 après normalisation de
l'alef et des espaces. Les autres lignes sont écartées et comptées. 72 contextes sont
partagés entre train et validation : on refait notre propre séparation dev/test.

**D-22 — Asymétrie de taille FR/AR, à rapporter explicitement.** 125 contextes arabes
contre plusieurs milliers d'articles français : la recherche en arabe est
artificiellement facile (moins de candidats). Les métriques FR et AR sont toujours
rapportées séparément, jamais moyennées sans le dire.

**D-23 — Les textes arabes n'ont ni diacritiques ni tatweel** (0 sur 125 contextes).
Dans l'expérience morphologique, l'effet de la configuration B viendra de l'alef, du
ya et des chiffres côté corpus, et des diacritiques côté questions seulement.

**D-24 — Sous-ensemble BSARD : 7 codes, Code Judiciaire compris.** Code Civil, Code
Judiciaire, Code Bruxellois du Logement, Code Pénal, Code d'Instruction Criminelle,
Code Wallon de l'Habitation Durable, Code de la Nationalité Belge : 6 250 articles sur
22 633, et les codes qui portent le plus de questions. Défini dans
`src/ingestion/corpus.py` (`CODES_BSARD`) ; corpus extrait figé par les hashes de
`corpus/extraction.json`. *Coût :* le Code Judiciaire pèse 2,2 M caractères à lui seul
(indexation plus longue), mais il porte 256 questions.

**D-25 — Questions BSARD classées en trois statuts.** Après fusion de 76 doublons
(union des articles annotés) : 948 répondables (tous les articles pertinents dans le
sous-ensemble), 53 candidates `hors_corpus` (aucun article pertinent dedans), 31
mixtes écartées (en partie seulement dans le corpus : ni répondables entièrement, ni
non-répondables). Les candidates `hors_corpus` ne deviennent des non-répondables
qu'après validation manuelle : le droit se recoupe d'un code à l'autre. Exemple tiré au
hasard : « Dois-je signaler ma grossesse à l'entretien d'embauche ? » est annotée sur la
Constitution, mais le Code Civil pourrait y répondre en partie. Validation prévue au
jour 4, en regardant pour chaque candidate les meilleurs passages trouvés par la
recherche : on cherche activement une réponse avant de déclarer qu'il n'y en a pas.
Les deux autres types de non-répondables (`hors_perimetre`, `piege`) sont écrits à la
main.

**D-26 — Défauts du texte source BSARD, traités à la normalisation et pas à
l'extraction.** Contrôle à l'œil de 5 extractions : (1) des paragraphes collés sans
espace (« représentant légal.B. § 1er. ») qui fabriquent des tokens comme `légal.B.` ;
(2) des chemins de section sans accents (« Des biens et des differentes modifications
de la propriete ») alors que les articles en ont ; (3) des articles très longs (jusqu'à
25 997 caractères pour l'art. 488bis du Code Civil). Le texte extrait reste celui de la
source (immuable) ; les corrections vont dans `texte_norm` (jour 3) et le découpage
traite (3). Côté arabe, le même contrôle montre `فى` écrit avec ى au lieu de ي, ce qui
confirme l'intérêt du repli du ya (D-23).

**D-27 — Composition du jeu d'évaluation : à trancher au jour 4.** Les sources
apportent 948 + 634 questions répondables, contre au plus 53 non-répondables récupérées.
Les métriques d'abstention (taux d'hallucination, courbe risque-couverture) dépendent
de la proportion de non-répondables : il faudra soit échantillonner les répondables
pour tenir les 25 %, soit rapporter les métriques par classe. Les métriques de
recherche, elles, profitent de toutes les répondables.

## Découpage et indexation (jour 3)

**D-28 — Recherche dense exacte, sans index HNSW.** À ~8 000 passages, le parcours
complet prend quelques millisecondes. Il est déterministe (aucun bruit
d'approximation dans les mesures) et reste exact avec le filtre `config`, alors qu'un
index HNSW filtré peut renvoyer moins de `k` résultats. *Coût :* à revoir au-delà de
~100 000 passages. Le plan prévoyait aussi un index GIN `tsvector` : inutile, la
recherche lexicale est en Python (D-09).

**D-29 — Un article = un passage ; seuls les articles longs sont découpés.** Mesuré
avec le tokenizer d'e5 : 101 tokens en médiane côté BSARD (p90 : 482, max : 6 531),
172 côté EgyLaw. Les « 300–500 tokens » du plan supposaient de regrouper des
articles, ce qui casserait l'unité de citation. Les documents longs sont coupés en
priorité aux frontières de structure (§, A., 1°), puis aux fins de phrase ; une coupe
forcée, avec 15 % de recouvrement, n'intervient qu'en dernier recours. Les passages
sont repérés par leurs positions de caractères dans le texte original : ce sont des
extraits exacts. *Coût :* des passages de tailles très inégales, ce qui avantage
mécaniquement les passages longs en BM25 (la normalisation par la longueur de BM25
compense en partie).

**D-30 — En-tête du document dans le texte vectorisé, pas dans le texte affiché.**
Pour BSARD, la référence et le chemin thématique (« Art. 655, Code Civil (Livre II…) —
Des servitudes… ») précèdent l'article dans l'entrée d'e5 : un article isolé ne dit
pas de quel code ni de quel sujet il relève, alors que les questions disent « à
Bruxelles », « en Wallonie ». Aucun en-tête pour EgyLaw (pas de titre informatif). Le
plafond de tokens du texte est abaissé de la taille de l'en-tête : rien n'est tronqué,
et un test le vérifie avec le vrai tokenizer. Effet à mesurer au jour 5.

**D-31 — Modèle e5 figé par révision, chargé à la demande.** `multilingual-e5-small`
au commit `614241f6`, sur CPU. Le modèle n'est chargé que si un vecteur manque dans le
cache : une réindexation entièrement en cache ne consomme pas ses ~470 Mo. torch est
installé en version CPU, y compris en CI.

## Harnais d'évaluation (jour 4)

**D-32 — Métriques de recherche au niveau du document.** La liste de passages est
ramenée à une liste de documents (chacun à son meilleur rang) avant de calculer hit@k,
recall@k, MRR et nDCG. Les mesures ne dépendent donc pas du découpage, et
l'article est l'unité de citation. *Coût :* pour les longs articles découpés, on ne
mesure pas si le bon *morceau* est trouvé ; une mesure au niveau du passage, à partir
des extraits d'ancre, reste possible pour EgyLaw et les questions manuelles.

**D-33 — Séparation dev/test par hash de l'identifiant.** Une question est en `dev` ou
en `test` selon le hash de son `qid`, pas selon un tirage aléatoire sur l'ensemble :
ajouter des questions ne déplace jamais celles déjà classées, et le jeu de test ne se
contamine pas au fil de l'annotation. *Coût :* la répartition par langue et par type
n'est équilibrée qu'en moyenne (vérifiée à l'usage).

**D-34 — Variantes régionales d'articles dans BSARD.** 140 articles existent en
plusieurs versions (`Art. 1754` et `Art. 1754_REGION_DE_BRUXELLES-CAPITALE`, 52
variantes germanophones, 27 « droit futur », 23 flamandes…) ; 70 questions ont une
variante parmi leurs ancres. Trouver la variante voisine compte comme une erreur, ce
qui pénalise un peu toutes les méthodes de la même façon. Gardé tel quel (deux
variantes ne s'appliquent pas au même territoire) et signalé dans les limites.

**D-35 — Validation des candidates `hors_corpus` : 38 proposées sur 53.** Pour chaque
candidate : les 5 meilleurs documents de la recherche dense, et une recherche manuelle
par mots-clés. 6 écartées comme `repondable_en_partie` (règlement collectif de dettes,
saisie mobilière, force majeure du Code civil…), 9 comme `doublon` (variantes
masculin/féminin ou région ajoutée). Règle appliquée : dans le doute, on écarte.
Propositions dans `eval/validation_hors_corpus.propositions.jsonl` ; elles n'entrent
dans le jeu qu'une fois confirmées. Deux pièges naturels repérés au passage :
« crédit à la consommation » contre le « prêt de consommation » du Code civil, et les
distances de plantation contre les distances de vues (art. 678-680).

**D-27 (tranchée) — Deux jeux distincts.** *Recherche* : toutes les questions
répondables (1 582), pour la puissance statistique. *Abstention* : toutes les
non-répondables validées, plus un échantillon de répondables trois fois plus grand,
tiré par hash et dans les mêmes proportions de langue, pour tenir 25 % de
non-répondables dans chaque langue. Cible : ~100 non-répondables (38 `hors_corpus`,
~25 `hors_perimetre`, ≥ 35 `piege`), dont au moins 20 en arabe, ce qui suppose de
les écrire à la main (aucune candidate `hors_corpus` arabe). La justesse des réponses
aux questions BSARD, qui n'ont pas de réponse de référence, sera jugée contre le
texte des articles annotés (jour 8).

**D-36 — Extraits arabes en quasi-doublons, à mesurer au jour 5.** En vérifiant une
question manuelle, le même passage (« إذا لم يتجاوز مال المطلوب حمايته ثلاثة آلاف
جنيه ») apparaît dans trois extraits EgyLaw distincts (identifiants différents car le
texte diffère ailleurs). Si une question source n'a pour ancre que l'un d'eux, trouver
un autre compte comme une erreur : les scores arabes seraient sous-estimés, et une
partie des 125 « documents » ne serait pas indépendante. À quantifier (similarité
entre extraits) avant de comparer les stratégies sur l'arabe.

**D-37 — Reformulations gardées à part.** Deux formulations de la même question ne
sont pas deux observations indépendantes : les compter gonflerait l'effectif et
resserrerait artificiellement les intervalles de confiance. Une seule formulation
entre dans le jeu ; les autres vont dans `eval/paraphrases.jsonl` (champ
`paraphrase_de`), pour une mesure séparée de la robustesse à la formulation : le
système s'abstient-il de la même façon quand on pose la même question autrement ?

## Trois stratégies et morphologie arabe (jour 5)

**D-36 (tranchée) — Pertinence étendue aux extraits qui contiennent la réponse.** Mesuré :
70 questions EgyLaw sur 634 ont leur réponse dans plusieurs extraits (jusqu'à 16).
Les cas extrêmes sont des réponses très courtes (« لا يلزم », « النيابة العامة »)
présentes dans des extraits sans rapport. Règle : un document est pertinent s'il
contient l'extrait de réponse normalisé, **si cet extrait fait au moins 5 mots**
(`src/eval/jeu.py`, `etendre_ancres`). 62 questions gagnent ainsi des documents
pertinents. C'est l'application directe de D-05 (l'ancre est l'extrait, pas
l'identifiant). L'empreinte du jeu change : les runs antérieurs ne sont plus
comparables et la ligne de base dense est refaite.

**D-38 — Cinq configurations morphologiques au lieu de quatre.** Le raciniseur ISRI
ramène les mots à leur racine (« والمطلقة » → « طلق ») : c'est une racinisation
lourde, alors que le plan parlait de racinisation légère. Les deux sont mesurées :
D = racinisation légère (préfixes et suffixes retirés : « والمطلقة » → « مطلقة »,
fonctions `pre32`/`suf32`/`waw` d'ISRI) ; E = racine ISRI. Les configurations ne
s'appliquent qu'à l'arabe ; le français garde toujours la même normalisation.

**D-39 — Recherche dense en mémoire pour l'évaluation.** Les 8 047 vecteurs (12 Mo)
sont chargés une fois et chaque question devient un produit scalaire. Même calcul et
même départage des ex aequo que la requête pgvector, vérifiés par un test. L'API
(jour 9) gardera la requête SQL.

**D-40 — BM25 et dense voient le même texte.** L'en-tête de l'article (référence et
chemin thématique, D-30) est ajouté au texte indexé par BM25 comme à celui des
embeddings : sinon la comparaison avantagerait une méthode. Paramètres BM25 par défaut
(k1 = 1,5, b = 0,75), non réglés : on compare des méthodes, pas des réglages.

**D-41 — Hybride : RRF sur les listes de documents.** La fusion porte sur les
classements de documents des deux branches (unité d'évaluation, D-32), k = 60 (valeur
de l'article d'origine de RRF, non réglée).

**D-42 — Configuration retenue : hybride RRF + racinisation légère (D) pour l'arabe.**
Seule, la racinisation légère améliore BM25 (hit@5 AR +2,4 pts, établi). Dans
l'hybride, le gain est de +1,3 pt de hit@5 et +0,8 pt de MRR en arabe, **non établi**
(IC 95 % : [−0,5 ; +3,0] et [−0,5 ; +2,2]). Retenue quand même : point estimé
meilleur, aucun coût mesurable, et motivation linguistique (l'arabe colle articles et
prépositions aux mots). Ce choix ne doit pas être présenté comme un gain démontré
dans l'hybride. La racine ISRI (E) est écartée : moins bonne que D (MRR −3,0 pts,
établi).

## Reranking (jour 6)

**D-43 — Cross-encodeur mmarco-mMiniLMv2-L12-H384, pas bge-reranker-v2-m3.** Le
second (568 M de paramètres, ~2,3 Go) est hors budget mémoire de la machine (Docker
et le modèle d'embeddings tournent déjà). Le premier (118 M, ~470 Mo) est multilingue
(français et arabe compris). Révision figée. Le passage reclassé pour chaque document
est son meilleur passage dans l'une des deux branches (rang minimal) ; les documents
au-delà des N premiers gardent l'ordre hybride.

**D-44 — Reranking adopté sur les 10 premiers documents.** Décision prise sur dev,
confirmée sur test (bootstrap apparié, 5 000 tirages) :

| Configuration | hit@5 FR | MRR FR | hit@5 AR | MRR AR | Latence médiane* |
|---|---|---|---|---|---|
| Hybride-D seul | 0,466 | 0,333 | 0,920 | 0,779 | 0,1 s |
| + reranking 10 | 0,482 | 0,355 | 0,961 | 0,854 | 2,7 s |
| + reranking 20 | 0,488 | 0,364 | 0,956 | 0,857 | 5,3 s |
| + reranking 30 | 0,484 | 0,366 | 0,956 | 0,854 | 7,9 s |

\* Sans cache, CPU de la machine de développement, 20 questions tirées au hasard,
hors génération. Le coût est linéaire : ~0,26 s par paire question-passage.

- Sur dev, le reranking 10 améliore le MRR dans les deux langues (FR +2,9 pts
  [+0,3 ; +5,5], AR +6,9 pts [+3,5 ; +10,3], établis) et le hit@5 arabe (+3,1 pts,
  établi).
- Sur test, le gain arabe est confirmé (hit@5 +5,2 pts, MRR +8,1 pts, établis). Le
  gain français **n'est pas confirmé** (MRR +1,6 pt [−0,9 ; +4,0]) : il est
  probablement réel mais faible ; ne pas le présenter comme démontré.
- 10 plutôt que 20 ou 30 : 20 et 30 n'apportent rien d'établi de plus sur dev, pour
  2 à 3 fois le coût. Le nombre de candidats a été choisi sur dev uniquement.
- Le reranking ne change presque pas le recall@20 (les documents sont déjà parmi les
  candidats) : il améliore l'ordre, donc ce que le LLM lira en premier.
- Coût accepté : 2,6 s de plus par question, sur CPU. Le reranking reste désactivable
  (paramètre), et un GPU diviserait ce coût.

## Génération ancrée (jour 6)

**D-45 — Gemini 3.5 Flash, réflexion « low », température 0.** Offre gratuite de
Google AI Studio (pas de clé payante, D-02). `gemini-2.5-flash` n'est plus ouvert aux
nouveaux comptes. Le niveau de réflexion interne est fixé explicitement (le défaut de
l'API peut changer) et entre dans la clé de cache. Mesuré sur un même prompt : la
latence vient surtout de la file d'attente de l'offre gratuite (« minimal », sans
réflexion : 66 s ; « low » : 32 s ; « high » : 50 s), pas de la réflexion. Réserve :
un modèle d'API n'a pas de révision figée comme un modèle Hugging Face ; le cache
disque fige les réponses obtenues, c'est lui qui rend les runs reproductibles.
Protections : cache par (modèle, prompt, paramètres), intervalle minimal de 4 s entre
appels, nouvelles tentatives à attente croissante sur 429 et 5xx ; les échecs ne
sont jamais mis en cache.

**D-46 — Le LLM lit les 5 premiers articles entiers, cités par leur doc_id.**
- Article entier plutôt que le passage qui l'a fait remonter : les articles sont
  courts (médiane 389 caractères) et un passage isolé d'un article long peut perdre
  la condition ou l'exception qui change la réponse. Plafond 6 000 caractères (62
  documents sur 6 375 le dépassent).
- 5 sources : le reranking place l'article de référence dans les 5 premiers pour
  96 % des questions arabes et 48 % des françaises (D-44).
- Citation [doc_id] (ex. [bsard:1010]) au lieu du [doc:page] du plan : le corpus est
  fait d'articles, pas de pages, et le doc_id est l'identifiant des annotations ;
  une citation se vérifie donc mécaniquement (fournie ? pertinente ?).

**D-47 — Ordonnancement « extrémités » corrigé.** La fonction du plan
(`out.insert(len(out) // 2 if i % 2 else 0, p)`) ne place pas les deux meilleures
sources aux extrémités : pour [1, 2, 3, 4, 5] elle donne [5, 3, 4, 2, 1] (la
moins pertinente en tête, exécution vérifiée). Remplacée
par `r[0::2] + r[1::2][::-1]` → [1, 3, 5, 4, 2] (1re en tête, 2e en dernier),
vérifiée par un test.

**D-48 — Évaluation de la génération étalée sur Gemini, 20 appels par jour.** Choix
de l'utilisateur (2026-12-18), parmi : second fournisseur gratuit, évaluation étalée,
modèle local. Conséquences :
- Plan réduit de 168 à **124 appels** : les 40 répondables (20 FR, 20 AR) dans les
  deux ordres, car la comparaison des ordres porte sur elles ; les 44 non
  répondables dans l'ordre par défaut (extrémités) seulement, car on y mesure
  l'abstention, pas l'ordre.
- Appels faits en tourniquet entre quatre groupes (répondables FR / AR, non
  répondables FR / AR) : si le quota coupe, ce qui est fait reste équilibré.
- Chaque lancement fait les appels manquants jusqu'au quota puis s'arrête proprement ;
  `--etat` donne l'avancement et des résultats provisoires sans aucun appel. Les
  résultats ne vont dans MLflow qu'une fois tout fait.
- Une question ne compte que si tous ses appels sont faits (comparaison appariée).
- Les 8 réponses « décroissant » déjà obtenues sur des non répondables ne servent
  plus ; 7 réponses restent utiles. Reste 117 appels, ~6 jours.
- Les jours 7 et 8 devront tenir dans le même budget : calibration d'abord sur les
  signaux de recherche (sans LLM), juge du jour 8 sur un autre modèle Gemini, qui a
  son propre quota.

## Abstention et calibration (jour 7)

**D-49 — Cible : « réponse possible ».** Sans le LLM, l'événement mesurable est : la
question est répondable ET un article de référence figure parmi les 5 sources
données au LLM (D-46). Sinon, s'abstenir est la bonne décision (réponse absente du
corpus, ou recherche qui ne l'a pas trouvée). Signaux : score du cross-encodeur du
1er document, marge sur le 2e, moyenne des trois premiers (D-44). Part de « réponse
possible » : AR 0,92 à 0,94 ; FR 0,45 environ.

**D-50 — Calibrateur « multi » (logistique sur les trois signaux + la langue).**
Choisi sur dev, en validation croisée à 5 plis, par le score de Brier, critère fixé
avant de voir les résultats. Brier mesure à la fois la calibration et le pouvoir de
séparer les cas. Sur test :

| Calibrateur | ECE [IC 95 %] | Brier | AUROC | AURC |
|---|---|---|---|---|
| brut (sigmoïde du score) | 0,118 [0,098 ; 0,149] | 0,180 | 0,827 | 0,156 |
| Platt | 0,033 | 0,160 | 0,827 | 0,156 |
| isotone | **0,025** | 0,160 | 0,824 | 0,166 |
| **multi** | 0,043 [0,034 ; 0,074] | **0,138** | **0,875** | **0,127** |

L'isotone a la meilleure ECE, mais « multi » classe nettement mieux les questions
(AUROC, AURC), ce qui compte pour choisir un seuil. Par langue (test) : FR AUROC
0,751, AR 0,906. L'ECE du plan excluait les probabilités nulles (`p > lo`) ;
corrigé et testé.

**D-51 — Risque cible 10 %, provisoire** *(français révisé à 15 % par D-58)*. Le seuil se choisit d'après le coût d'une
erreur ; c'est une décision de l'utilisateur. 10 % est une valeur par défaut, en
attendant le signal du LLM et la décision sur le français (voir D-52).

**D-52 — Seuils par langue + plafond de non répondables répondues (10 %).** Trois
stratégies comparées, seuils toujours appris sur dev seulement :
- un seuil global (le plan) : à 10 % de risque cible, le risque réel sur test est de
  9,0 % en moyenne, mais de **26,5 % en français** (2,6 % en arabe). L'arabe, plus
  facile, masque le français.
- un seuil par langue : en arabe, dev n'a que 10 non répondables sur 335, donc tout
  répondre tient déjà le risque cible. Le seuil descend et le système répond aux
  **13 non répondables arabes du test**. Le score brut les sépare pourtant très bien
  (AUROC non répondables vs répondables trouvées : AR 0,976, FR 0,844) ; c'est la
  rareté des négatifs qui piège le choix du seuil.
- **retenue** : un seuil par langue, avec en plus au plus 10 % des non répondables
  de la langue (sur dev) recevant une réponse. Sur test, à 10 % de risque cible :
  **0/43 non répondables répondues** ; arabe : couverture 74,9 %, risque 2,1 % ;
  français : couverture 3,6 %, risque 26,3 %.

Réserves :
1. Le choix de stratégie a été fait **après avoir vu les résultats sur test** (les
   seuils restent appris sur dev seulement). Ces chiffres de test sont donc
   légèrement optimistes ; une confirmation sur des questions nouvelles serait
   nécessaire.
2. En arabe, la contrainte repose sur 10 non répondables de dev : le seuil est
   grossier.
3. **En français, la confiance de la recherche ne permet pas de tenir 10 %** : le
   système s'abstient presque toujours, et même ses rares réponses ont un risque
   d'environ 25 %. Il ne faut pas lire ce risque comme le taux d'erreur final : il
   compte comme erreur toute recherche qui a manqué l'article, alors que le LLM peut
   encore s'abstenir dans ce cas (INFORMATION_ABSENTE). Le signal du LLM sera
   combiné quand l'évaluation D-48 sera complète. La vraie cause est en amont :
   recall@20 FR 0,44 (D-44).

## API, interface, observabilité (jour 9)

**D-53 — Décideur d'abstention exporté en JSON.** `python -m src.eval.abstention`
écrit `data/abstention/decideur.json` : moyennes et échelles de standardisation,
coefficients de la régression logistique, seuils par langue, métadonnées (risque
cible, stratégie, empreinte du jeu). Lisible, comparable d'une version à l'autre,
et le charger n'exécute aucun code (contrairement à pickle / joblib). Vérifié : mêmes
probabilités que scikit-learn (écart 2·10⁻¹⁶). Un seuil infini (« toujours
s'abstenir ») est écrit `null`.

**D-54 — Ordre des décisions dans l'API.**
1. Recherche, puis confiance calibrée. Sous le seuil de la langue : abstention
   **sans appel au LLM** (motif `confiance_insuffisante`), ce qui préserve le quota
   gratuit.
2. Au-dessus : génération. Le LLM répond INFORMATION_ABSENTE, même accompagné d'un
   autre texte : abstention (`information_absente`).
3. Réponse sans aucune citation, ou citant une source non fournie : abstention
   (`citations_invalides`), et le texte n'est pas affiché. Une réponse juridique
   sans source vérifiable ne doit pas être montrée.
4. Quota Gemini atteint ou panne : abstention technique (`llm_indisponible`).
Toute abstention renvoie les 5 meilleurs passages. Le champ `faithfulness` reste
`null` jusqu'au jour 8.

**D-55 — Interface : trois éléments.** Champ de question, réponse avec sources
dépliables (citations numérotées [1], [2]… au lieu des doc_id), confiance en clair
avec le seuil de la langue. L'arabe s'affiche de droite à gauche. Tout texte venant
du LLM ou du corpus est échappé avant affichage HTML (testé). L'interface ne fait
qu'appeler l'API. *Mise en œuvre Streamlit remplacée par D-57 ; les trois éléments
et l'échappement restent.*

**D-56 — Observabilité : table `ops.requetes`.** Une ligne par requête : question,
langue, statut, motif, confiance, seuil, latences (recherche, LLM, total), appel au
LLM ou non, réponse en cache ou non, tokens, modèle, sources, citations,
faithfulness (jour 8). Pas de coût estimé : l'offre gratuite ne coûte rien, et les
tokens permettront de le calculer pour une offre payante. Un échec d'écriture est
journalisé sans faire échouer la réponse. Les questions sont stockées en clair dans
la base locale.

Réserve : l'API et l'évaluation D-48 partagent le même quota (20 appels par jour pour
`gemini-3.5-flash`). Tant que l'évaluation n'est pas finie, une question posée dans
l'interface prend un appel au lot du jour, ou reçoit `llm_indisponible` si le lot a
déjà tout consommé.

**D-57 — Interface web statique servie par FastAPI (remplace Streamlit).** Une page
HTML/CSS/JavaScript sans framework ni étape de build (`src/web/`), servie par l'API
elle-même : `/` et `/static`. Une seule commande à lancer, même origine que l'API
(pas de CORS), aucune dépendance Python ou Node de plus. Le design suit la maquette
fournie (thème sombre, titre en dégradé, exemples cliquables), avec trois écarts
voulus :
- pas de bouton « joindre un fichier » : le système ne lit que son propre corpus, un
  bouton sans effet tromperait l'utilisateur ;
- la promesse « confidentialité / en toute sécurité » est remplacée par un texte
  exact : les questions sont enregistrées dans la base locale (D-56) et envoyées à
  Gemini quand la confiance dépasse le seuil ;
- les exemples de la maquette passent tous sous le seuil (confiance 0,57 à 0,74) et
  donneraient une abstention ; ils sont remplacés par quatre questions mesurées au
  dessus du seuil (0,91 à 0,96), deux en français, deux en arabe.
Tout texte venant de l'API est inséré par `textContent`, jamais par `innerHTML`
(testé). Bascule FR/AR avec mise en page de droite à gauche. Modes `?demo=repondu`
et `?demo=abstention` pour montrer l'interface sans consommer de quota, signalés
comme démonstration à l'écran.
Page d'accueil centrée et sans défilement sur ordinateur (hauteurs en `vh`) ; quand
une réponse s'affiche, l'illustration et les exemples se replient et seule la zone de
réponse défile. Le bandeau de slogan et la bande des trois garanties ont été retirés à
la demande de l'utilisateur ; l'information sur les données reste dans « À propos ».
Révision visuelle : l'illustration (balance et livres) est retirée, la page passe en
une colonne centrée de style épuré (surfaces discrètes à bordure fine, zone de saisie
avec bouton intégré, exemples en grille 2 x 2, logo neutre).

**D-58 — Risque cible par langue : 15 % en français, 10 % en arabe (2026-12-18).**
À 10 %, le français ne répondait qu'à 3,6 % des questions de test (14 bonnes réponses
sur 232 possibles) et ne tenait pas la cible : 26 % d'erreur réelle. La calibration
française est faible (AUROC 0,75) parce que la recherche en français l'est ; aucun
seuil ne descend sous ~22 % de risque réel. Mesures sur test (521 questions fr) :

| Cible fr | Seuil | Couverture | Bonnes réponses | Risque réel | Hors corpus répondues |
|---|---|---|---|---|---|
| 10 % | 0,891 | 3,6 % | 14 / 232 | 26,3 % | 0 / 30 |
| **15 %** | **0,728** | **15,0 %** | **61 / 232** | **21,8 %** | **1 / 30** |
| 20 % | 0,683 | 19,8 % | 78 / 232 | 24,3 % | 2 / 30 |
| 25 % | 0,622 | 25,7 % | 98 / 232 | 26,9 % | 2 / 30 |

15 % donne 4 fois plus de bonnes réponses que 10 % avec le risque réel le plus bas
du tableau. « Erreur » signifie ici « article de référence absent des 5 sources » :
le LLM peut encore répondre « information absente » (second filet), donc le risque vu
par l'utilisateur devrait être plus bas. Choisi par l'utilisateur sur cette base.
Réserves : 78 réponses seulement (incertitude d'environ ±9 points) ; ne jamais
annoncer « 10 % d'erreur » pour le français ; choix à remesurer quand le signal du
LLM sera ajouté à la calibration (après D-48). L'arabe ne change pas (seuil 0,879,
75 % de couverture, 2 % de risque). Le plafond de non répondables (D-52) reste actif.

**D-59 — Vérification d'attribution : découpage par règles, juge NLI local.** Le plan
proposait de faire découper les réponses en affirmations par le LLM. Écarté : le quota
gratuit (20 appels par jour) est pris par l'évaluation D-48, et les réponses de Gemini
sont déjà découpées (une phrase ou une puce par idée, chacune suivie de ses
citations). Découpage par règles (`src/verification/affirmations.py`) : une ligne puis
une phrase = une affirmation, avec ses propres citations ; une phrase sans citation
(introduction) hérite de toutes celles de la réponse. Juge : NLI local
`mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (558 Mo, révision figée), option du
plan préférée au juge LLM (pas de quota, déterministe, en cache). Une affirmation qui
cite une source non fournie au LLM est non soutenue d'office. Faithfulness = part des
affirmations soutenues. Dans l'API, elle est calculée pour chaque réponse et renvoyée
dans `faithfulness`, journalisée dans `ops.requetes`, affichée dans l'interface ; elle
ne bloque pas la réponse (une panne du vérificateur donne `null`).

**D-60 — Réglages du vérificateur, et ce qu'ils corrigent.**
- *Garde-fou sur la nature des délais.* Cas témoin du plan : le NLI juge « quinze
  jours » impliqué par « quinze jours ouvrables » à 0,98, plus haut que la phrase
  identique (0,91) : aucun seuil ne peut le rattraper. En droit, un délai ouvrable,
  franc ou calendaire ne se calcule pas pareil ; une affirmation qui perd ce
  qualificatif est donc non soutenue. Règle étroite (jours, mois, ans + ouvrables,
  ouvrés, francs, calendaires ; « أيام عمل »), testée aussi hors du cas du plan.
- *Fenêtres de 128 tokens.* Les modèles NLI sont entraînés sur des prémisses d'une ou
  deux phrases. Avec des fenêtres de 512 tokens, une phrase d'introduction fidèle
  (« financé conjointement » pour « à frais communs ») tombait à 0,01. Les textes
  arabes peu ponctués sont coupés en demi-fenêtres pour que les fenêtres se
  chevauchent de moitié (sans cela, une règle et son exception voisines étaient
  séparées). Choix fait sur un principe, pas sur un réglage fin des réponses
  évaluées ; à confirmer par l'accord avec l'annotation humaine, qui dira si les
  fenêtres courtes laissent passer de faux soutiens (condition coupée).
- *Pré-filtre : 4 fenêtres par affirmation*, celles qui partagent le plus de mots
  avec elle. Mêmes verdicts et mêmes probabilités sur les réponses disponibles,
  2,2 s par réponse au lieu de 7,4 s.

Cas témoins : 18/18 (14 du plan ou évidents, en français et en arabe, et 4 sur la
nature des délais). Sans le garde-fou : 17/18.
