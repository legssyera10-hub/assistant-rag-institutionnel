"""Harnais d'évaluation de la recherche : une méthode → métriques par question,
agrégats par langue avec intervalles de confiance, run MLflow.

Usage : python -m src.eval.recherche --methode dense [--split test]

Les métriques sont calculées sur les documents (articles), pas sur les passages : la
liste de passages est ramenée à une liste de documents, chacun à son meilleur rang.
Les mesures restent ainsi comparables entre deux découpages (D-32).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.eval.jeu import QuestionEval, charger_jeu
from src.eval.metriques import (
    dedoublonner,
    hit_at_k,
    moyenne_ic,
    mrr,
    ndcg_at_k,
    recall_at_k,
)
from src.retrieval.pipeline import K_PASSAGES, N_CANDIDATS_RERANK, PROFONDEUR
from src.utils.config import get_settings
from src.utils.logs import setup_logging

log = logging.getLogger(__name__)

KS = (1, 5, 10, 20, 100)
# Un classeur : liste de questions → pour chacune, documents classés (meilleur d'abord)
Classeur = Callable[[list[QuestionEval]], list[list[str]]]


def evaluer(
    questions: list[QuestionEval], classements: list[list[str]]
) -> pd.DataFrame:
    lignes = []
    for q, docs in zip(questions, classements, strict=True):
        p = q.docs_pertinents
        rangs = [i for i, d in enumerate(docs, 1) if d in p]
        ligne = {
            "qid": q.qid,
            "langue": q.langue,
            "origine": q.origine,
            "type": q.type,
            "split": q.split,
            "n_pertinents": len(p),
            "rang_premier": rangs[0] if rangs else None,
            "mrr": mrr(p, docs),
            "ndcg_10": ndcg_at_k(p, docs, 10),
        }
        for k in KS:
            ligne[f"hit_{k}"] = hit_at_k(p, docs, k)
            ligne[f"recall_{k}"] = recall_at_k(p, docs, k)
        lignes.append(ligne)
    return pd.DataFrame(lignes)


METRIQUES_RAPPORT = ("hit_1", "hit_5", "recall_5", "recall_20", "mrr", "ndcg_10")


def agreger(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par groupe (tout, fr, ar) et par métrique : moyenne, IC 95 %, n."""
    groupes = {"tout": df, **{lg: g for lg, g in df.groupby("langue")}}
    lignes = []
    for nom, g in groupes.items():
        for m in METRIQUES_RAPPORT:
            moy, bas, haut, n = moyenne_ic(g[m].to_numpy())
            lignes.append(
                {
                    "groupe": nom,
                    "metrique": m,
                    "moyenne": moy,
                    "ic_bas": bas,
                    "ic_haut": haut,
                    "n": n,
                }
            )
    return pd.DataFrame(lignes)


def empreinte_jeu(questions: list[QuestionEval]) -> str:
    """Hash du jeu évalué (identifiants et documents pertinents) : deux runs ne se
    comparent que sur le même jeu."""
    contenu = json.dumps(
        sorted((q.qid, sorted(q.docs_pertinents)) for q in questions),
        ensure_ascii=False,
    )
    return hashlib.sha256(contenu.encode()).hexdigest()


# --- Classeurs ------------------------------------------------------------------------


def classeur_dense(config: str) -> Classeur:
    from src.index.embeddings import embed_questions
    from src.retrieval.dense import IndexDenseMemoire
    from src.utils.db import connect

    settings = get_settings()
    with connect(settings) as conn:
        index = IndexDenseMemoire(conn, config)

    def classer(questions) -> list[list[str]]:
        vecteurs = embed_questions(
            [q.question for q in questions], cache_dir=settings.cache_dir
        )
        return [
            dedoublonner([r.doc_id for r in index.rechercher(v, k=K_PASSAGES)])[
                :PROFONDEUR
            ]
            for v in vecteurs
        ]

    return classer


def passages_lexicaux(config: str) -> list[dict]:
    """Passages de la configuration, avec le même en-tête que pour les embeddings
    (D-30) : les deux méthodes voient le même texte, la comparaison est équitable."""
    from src.index.indexer import ENTETES, texte_a_vectoriser
    from src.utils.db import connect

    with connect() as conn:
        lignes = conn.execute(
            """SELECT p.passage_id, p.doc_id, p.langue, p.texte, d.source, d.titre,
                      d.section
               FROM passages p JOIN documents d USING (doc_id)
               WHERE p.config = %s ORDER BY p.passage_id""",
            (config,),
        ).fetchall()
    return [
        {
            "passage_id": pid,
            "doc_id": doc_id,
            "langue": langue,
            "texte": texte_a_vectoriser(
                ENTETES[source]({"titre": titre, "section": section}), texte
            ),
        }
        for pid, doc_id, langue, texte, source, titre, section in lignes
    ]


def classeur_bm25(config: str, morpho: str) -> Classeur:
    from src.retrieval.lexical import IndexBM25

    index = IndexBM25(passages_lexicaux(config), morpho=morpho)

    def classer(questions) -> list[list[str]]:
        return [
            dedoublonner(
                [
                    p["doc_id"]
                    for p in index.rechercher(q.question, q.langue, K_PASSAGES)
                ]
            )[:PROFONDEUR]
            for q in questions
        ]

    return classer


def classeur_hybride(config: str, morpho: str) -> Classeur:
    """RRF sur les listes de DOCUMENTS des deux branches (unité d'évaluation, D-32)."""
    from src.retrieval.hybride import rrf

    dense, lexical = classeur_dense(config), classeur_bm25(config, morpho)

    def classer(questions) -> list[list[str]]:
        return [
            rrf([d, lx])[:PROFONDEUR]
            for d, lx in zip(dense(questions), lexical(questions), strict=True)
        ]

    return classer


def classeur_hybride_rerank(
    config: str, morpho: str, n_candidats: int = N_CANDIDATS_RERANK
) -> Classeur:
    """Chaîne retenue (src.retrieval.pipeline) : hybride, puis reclassement des
    `n_candidats` premiers documents par le cross-encodeur."""
    from src.index.embeddings import embed_questions
    from src.retrieval.pipeline import Recherche

    settings = get_settings()
    recherche = Recherche(config, morpho, n_candidats, cache_dir=settings.cache_dir)

    def classer(questions) -> list[list[str]]:
        vecteurs = embed_questions(
            [q.question for q in questions], cache_dir=settings.cache_dir
        )
        return [
            [r.doc_id for r in recherche.classer(q.question, q.langue, v)]
            for q, v in zip(questions, vecteurs, strict=True)
        ]

    return classer


def construire_classeur(
    methode: str, config: str, morpho: str, n_candidats: int = N_CANDIDATS_RERANK
) -> Classeur:
    if methode == "hybride-rerank":
        return classeur_hybride_rerank(config, morpho, n_candidats)
    if methode == "dense":
        return classeur_dense(config)
    if methode == "bm25":
        return classeur_bm25(config, morpho)
    if methode == "hybride":
        return classeur_hybride(config, morpho)
    raise ValueError(f"Méthode inconnue : {methode!r}")


def parametres_index(config: str) -> dict:
    from src.utils.db import connect

    with connect() as conn:
        ligne = conn.execute(
            "SELECT hash_extraction, modele, revision, parametres FROM indexations "
            "WHERE config = %s",
            (config,),
        ).fetchone()
    if ligne is None:
        raise RuntimeError(f"Configuration {config!r} non indexée")
    h, modele, revision, params = ligne
    return {
        "hash_extraction": h,
        "modele": modele,
        "revision": revision,
        **{f"decoupage.{k}": v for k, v in params.items()},
    }


def journaliser_mlflow(params: dict, df: pd.DataFrame, agregats: pd.DataFrame) -> str:
    import mlflow

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment("recherche")
    with mlflow.start_run(run_name=params.get("nom", params["methode"])) as run:
        mlflow.log_params(params)
        for a in agregats.itertuples():
            if a.n:
                mlflow.log_metric(f"{a.metrique}_{a.groupe}", a.moyenne)
                mlflow.log_metric(f"{a.metrique}_{a.groupe}_ic_bas", a.ic_bas)
                mlflow.log_metric(f"{a.metrique}_{a.groupe}_ic_haut", a.ic_haut)
        with tempfile.TemporaryDirectory() as d:
            df.to_csv(Path(d) / "par_question.csv", index=False, encoding="utf-8")
            agregats.to_csv(Path(d) / "agregats.csv", index=False, encoding="utf-8")
            mlflow.log_artifacts(d)
        return run.info.run_id


def executer(
    methode: str,
    morpho: str,
    config: str,
    questions,
    *,
    mlflow_actif: bool,
    split,
    n_candidats: int = N_CANDIDATS_RERANK,
) -> pd.DataFrame:
    """Un run : classement, métriques, agrégats, et run MLflow si demandé."""
    debut = time.perf_counter()
    classements = construire_classeur(methode, config, morpho, n_candidats)(questions)
    duree = time.perf_counter() - debut
    df = evaluer(questions, classements)
    agregats = agreger(df)
    nom = methode if methode == "dense" else f"{methode}-{morpho}"
    if methode == "hybride-rerank":
        nom = f"hybride-{morpho}-rerank{n_candidats}"
    log.info("%s : %.1f s pour %s questions", nom, duree, len(questions))
    if mlflow_actif:
        params = {
            "methode": methode,
            "morpho": morpho if methode != "dense" else "-",
            "config": config,
            "split": split,
            "n_questions": len(questions),
            "n_candidats_rerank": (n_candidats if methode == "hybride-rerank" else "-"),
            "empreinte_jeu": empreinte_jeu(questions),
            **parametres_index(config),
        }
        journaliser_mlflow({**params, "nom": nom}, df, agregats)
    return agregats.assign(run=nom)


# Plan du jour 5 : les trois stratégies (normalisation B), puis l'expérience
# morphologique sur la branche lexicale (A à E)
PLAN_JOUR5 = [("dense", "B"), ("bm25", "B"), ("hybride", "B")] + [
    ("bm25", m) for m in "ACDE"
]


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methode",
        choices=["dense", "bm25", "hybride", "hybride-rerank", "plan-jour5"],
    )
    parser.add_argument("--morpho", choices=list("ABCDE"), default="B")
    parser.add_argument("--config", default="struct-v1")
    parser.add_argument("--split", choices=["dev", "test", "tout"], default="tout")
    parser.add_argument("--sans-mlflow", action="store_true")
    parser.add_argument("--n-candidats", type=int, default=N_CANDIDATS_RERANK)
    args = parser.parse_args()

    questions = [
        q
        for q in charger_jeu()
        if q.repondable and (args.split == "tout" or q.split == args.split)
    ]
    log.info("%s questions répondables (split %s)", len(questions), args.split)
    plan = PLAN_JOUR5 if args.methode == "plan-jour5" else [(args.methode, args.morpho)]
    resultats = pd.concat(
        executer(
            m,
            morpho,
            args.config,
            questions,
            mlflow_actif=not args.sans_mlflow,
            split=args.split,
            n_candidats=args.n_candidats,
        )
        for m, morpho in plan
    )
    for groupe in ("tout", "fr", "ar"):
        t = resultats[resultats.groupe == groupe].pivot(
            index="run", columns="metrique", values="moyenne"
        )
        print(f"\n== {groupe}\n{t[list(METRIQUES_RAPPORT)].round(3).to_string()}")


if __name__ == "__main__":
    main()
