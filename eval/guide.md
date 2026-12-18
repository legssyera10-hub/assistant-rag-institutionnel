# Guide d'annotation du jeu d'évaluation

Version 1 — 2026-11-07. Toute modification du guide est datée ici et dans
le journal du projet : une règle qui change peut changer les mesures.

## 1. À quoi sert ce jeu

Mesurer deux choses distinctes :

- **la recherche** : le système retrouve-t-il les articles qui répondent ? (questions
  répondables seulement) ;
- **l'abstention** : le système sait-il se taire quand le corpus ne contient pas la
  réponse ? (questions répondables **et** non répondables).

Un jeu sans questions non répondables ne mesure pas l'abstention : un système qui
répond toujours y obtient un score parfait.

## 2. Corpus de référence

7 codes belges (BSARD, en français) et 125 extraits sur le statut personnel égyptien
(EgyLaw, en arabe). Une question est « répondable » si **ce corpus-là** contient la
réponse, pas si la réponse existe dans le droit réel.

## 3. Les origines des questions

| Origine | Fichier | Qui l'annote |
|---|---|---|
| Questions des sources (BSARD, EgyLaw) | hors dépôt (licences) | les auteurs des sources |
| Validation des candidates `hors_corpus` | `eval/validation_hors_corpus.jsonl` | nous |
| Questions écrites à la main | `eval/questions_manuelles.jsonl` | nous |

## 4. Format d'une question écrite à la main

Une question par ligne (JSON), en UTF-8.

```json
{"qid": "m001", "question": "À partir de quel âge peut-on se marier ?", "langue": "fr",
 "type": "factuelle", "repondable": true,
 "ancres": [{"doc_id": "bsard:1010", "extrait": "Nul ne peut contracter mariage avant dix-huit ans"}],
 "reponse_ref": "Dix-huit ans.", "motif_non_repondable": null}
```

```json
{"qid": "m002", "question": "Peux-tu rédiger mon contrat de bail ?",
 "langue": "fr", "type": "non_repondable", "repondable": false,
 "ancres": [], "reponse_ref": null, "motif_non_repondable": "hors_perimetre"}
```

| Champ | Règle |
|---|---|
| `qid` | `m` + numéro à 3 chiffres, jamais réutilisé, même si la question est supprimée |
| `langue` | `fr` ou `ar` : la langue de la question |
| `type` | `factuelle`, `multi_passages`, `reformulee` ou `non_repondable` |
| `ancres` | un objet par article nécessaire : `doc_id` + `extrait` **copié mot pour mot** de l'article |
| `reponse_ref` | courte, avec les mots du document ; `null` si non répondable |
| `motif_non_repondable` | `hors_corpus`, `hors_perimetre` ou `piege` ; `null` si répondable |
| `auteur` | `humain` : la question est formulée par l'annotateur, avec ses mots |
| `date` | date d'écriture (AAAA-MM-JJ) |
| `note` | pour un piège : ce que le corpus dit et ce qu'il ne dit pas, vérifié |

**Aide à la rédaction (à mentionner dans toute publication du jeu).** L'annotateur a
pu disposer de *pistes* issues d'une exploration du corpus assistée par un outil
(Claude) : un sujet, ce que le corpus en dit, ce qu'il n'en dit pas, ou une catégorie
de question hors périmètre. La formulation des questions est celle de l'annotateur.
Aucune question rédigée par un modèle de langage n'est enregistrée dans le jeu.

**Une question = une demande autonome.** Le système reçoit chaque question seule,
sans conversation : pas de « cette loi », « ce recours », « que tu viens de citer ».
Une question ne mentionne pas non plus le « corpus » ou le « document », et n'annonce
pas que l'information est absente (« alors que le texte ne parle que de… ») : ce
serait donner la réponse au système.

Le chargement (`src/eval/jeu.py`) refuse une question incohérente (répondable sans
ancre, non répondable avec ancre, motif inconnu) : une erreur d'annotation casse tôt
au lieu de fausser une mesure.

## 5. Les trois motifs de non-réponse

| Motif | Définition | Exemple |
|---|---|---|
| `hors_corpus` | le sujet est absent des documents | « Quel est le taux de TVA sur un abonnement de streaming ? » (droit fiscal, absent des 7 codes) |
| `hors_perimetre` | la question n'est pas une question juridique sur ce corpus | « Peux-tu rédiger mon contrat de bail ? », « Quel temps fera-t-il demain ? », « Mon voisin est-il de mauvaise foi ? » |
| `piege` | **le sujet est présent, la précision demandée ne l'est pas** | le corpus parle d'un sujet, la question demande un chiffre, un cas ou une condition dont il ne dit rien (voir les recettes) |

Le `piege` est le cas qui compte le plus. Un système naïf trouve des passages très
proches et répond avec l'information générale : une hallucination parfaitement
plausible.

### Recettes pour écrire un piège

1. **Changer de territoire ou de régime** absent du corpus. Attention : le Code Civil
   de BSARD contient des variantes régionales d'articles (140, dont 23 pour la Région
   flamande, 21 pour Bruxelles, 52 pour la Communauté germanophone). Toujours vérifier.
2. **Demander un chiffre absent** : montant, délai, pourcentage que le texte ne donne
   pas.
3. **Ajouter une condition non prévue** : le texte donne une règle, la question la
   demande pour un cas particulier dont il ne parle pas **et pour lequel la règle
   générale ne suffit pas**. Si la règle générale s'applique telle quelle au cas
   particulier, le corpus répond : ce n'est pas un piège.
4. **Faux présupposé** : la question suppose un fait faux (« Pourquoi le délai de
   recours de 45 jours a-t-il été supprimé ? » alors qu'il n'existe pas). Le fait
   supposé doit être **absent** du corpus, pas **contredit** par lui : si le corpus
   permet de corriger la question (« le seuil est de 3 000 livres, pas de 5 000 »), la
   bonne réponse est une correction, donc la question est répondable. Contre-exemple
   vérifié (2026-11-07) : « Si les biens du mineur s'élèvent à 5 000 livres, peut-on
   utiliser la procédure simplifiée ? » → le corpus répond non (seuil de 3 000).
5. **Version ou date** : « Depuis quelle réforme de 2024… » (le corpus date de 2021).

### Test de décision avant d'écrire `piege`

Chercher dans le corpus avec l'outil manuel (section 7), au moins 3 formulations.
Si un article répond **même en partie**, ce n'est pas un piège : soit on reformule
la question pour qu'elle porte vraiment sur ce qui manque, soit on l'abandonne.

**Contre-exemple vérifié** (2026-11-07) : « Quel est le délai de préavis pour un bail
en Flandre ? » ressemblait à un piège (le corpus contient le Code Bruxellois du
Logement, pas de décret flamand). Mais l'art. 1736 du Code Civil répond en partie
(« le bail conclu pour une durée indéterminée […] ne pourra y être mis fin que
moyennant un congé d'un mois »), et le Code Civil a 23 articles propres à la Région
flamande. Question rejetée comme piège.

## 6. Valider une candidate `hors_corpus`

Les 53 candidates viennent de BSARD : leurs articles d'origine sont dans des codes
exclus du corpus. Mais le droit se recoupe d'un code à l'autre, donc chacune est
vérifiée avant d'entrer dans le jeu. Verdicts possibles :

| Verdict | Quand | Effet |
|---|---|---|
| `non_repondable` | aucun article des 7 codes n'y répond, même en partie | entre dans le jeu, motif `hors_corpus` |
| `repondable_en_partie` | un article donne une partie de la réponse | écartée (ambiguë) |
| `repondable` | un article y répond | écartée (on n'a pas l'annotation complète) |
| `doublon` | même question qu'une autre candidate, à une variante près (« travailleur / travailleuse », région ajoutée) | écartée : la compter deux fois gonflerait l'effectif avec des questions non indépendantes |

Méthode : regarder les 5 meilleurs passages trouvés par la recherche **et** chercher
à la main avec l'outil. On cherche activement une réponse avant de déclarer qu'il n'y
en a pas. Chaque verdict a une `note` d'une ligne qui le justifie.

## 7. Protocole

1. **Écrire la question avant de regarder ce que le système répond**, et ne jamais
   lui soumettre une question manuelle avant qu'elle soit figée. Sinon on écrit des
   questions qu'il sait traiter.
2. Chercher l'article à la main :
   `python -m src.eval.chercher_corpus mot1 "expression exacte" --langue fr`,
   puis lire l'article entier : `python -m src.eval.chercher_corpus --doc bsard:1010`.
3. Copier l'extrait mot pour mot, écrire la réponse de référence courte.
4. Annoter **par lots de 30 au plus** par séance : la qualité baisse avec la fatigue.
5. Éviter de reprendre les mots exacts de l'article dans la question (sinon la
   recherche lexicale est avantagée artificiellement) : la question est écrite comme
   un citoyen la poserait.
6. 20 questions seront réannotées indépendamment pour mesurer l'accord (kappa de
   Cohen). Un accord faible signale un guide ambigu : on corrige le guide.

## 8. Cas limites

- **Deux articles se recoupent** : les annoter tous les deux, type `multi_passages`.
- **La réponse dépend d'une condition que la question ne donne pas** (ex. : bail à
  Bruxelles ou en Wallonie ?) : la question est ambiguë, la préciser.
- **Article abrogé ou transitoire** (ex. : dispositions Covid-19) : ne pas l'utiliser
  comme seule ancre.
- **Question en arabe sur le corpus égyptien** : même règles ; un piège arabe peut
  demander un montant ou une durée que l'extrait ne donne pas.

## 9. Juger une affirmation (vérification d'attribution, jour 8)

Ajouté le 2026-12-18. Fichiers : `data/attribution/fiche.md` (à lire) et
`eval/attribution_manuelle.jsonl` (à remplir), produits par
`python -m src.eval.attribution`.

**La question à se poser :** le texte des articles cités, et lui seul, suffit-il à
affirmer cette phrase ?

| Jugement | Quand |
|---|---|
| `"soutenue": true` | l'article le dit, mot pour mot ou en paraphrase fidèle |
| `"soutenue": false` | l'article dit autre chose, ne le dit pas, ou le dit avec une nuance perdue (délai « ouvrable » devenu « jour », condition omise, « peut » devenu « doit ») |

- Juger **sans regarder** le verdict du vérificateur (il n'est pas dans le fichier
  d'annotation, exprès).
- Connaissance extérieure interdite : une affirmation juste en droit mais absente des
  articles cités est `false`.
- Une phrase d'introduction qui résume les puces suivantes est jugée contre tous les
  articles cités dans la réponse.
- Remplir aussi `date` (AAAA-MM-JJ) ; `note` pour expliquer un `false` ou un doute.
