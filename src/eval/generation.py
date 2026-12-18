"""Évaluation de la génération ancrée (jour 6) : mesures automatiques, sans juge.

Pour chaque question, une seule recherche, puis une génération par ordre des
sources (décroissant / extrémités). Mesures :
- abstention (marqueur seul) et marqueur présent avec du texte (cas ambigu) ;
- citations hors sources : identifiant cité qui n'était pas fourni = invention ;
- citation pertinente : la réponse cite au moins un article de référence. Mesuré
  seulement quand un article de référence figurait parmi les sources : sinon le
  LLM ne peut pas le citer, et l'échec revient à la recherche.

La fidélité de chaque affirmation à sa source (NLI, juge) relève du jour 8.

Usage : python -m src.eval.generation [--split dev] [--n-par-langue 20]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.comparer import diff_appariee
from src.eval.jeu import QuestionEval, charger_jeu
from src.generation.llm import ClientLLM
from src.generation.prompt import ORDRES
from src.generation.repondre import K_SOURCES, Assistant, charger_sources
from src.retrieval.pipeline import Recherche
from src.utils.config import get_settings
from src.utils.logs import setup_logging

log = logging.getLogger(__name__)


def echantillon(split: str, n_par_langue: int, seed: int = 0) -> list[QuestionEval]:
    """Toutes les non répondables du split (elles sont rares) + n répondables tirées
    au hasard par langue (le quota gratuit limite le nombre d'appels)."""
    jeu = [q for q in charger_jeu() if q.split == split]
    rng = random.Random(seed)
    choisies = [q for q in jeu if not q.repondable]
    for langue in ("fr", "ar"):
        pool = sorted(
            (q for q in jeu if q.repondable and q.langue == langue),
            key=lambda q: q.qid,
        )
        choisies += rng.sample(pool, min(n_par_langue, len(pool)))
    return choisies


def ligne(q: QuestionEval, ordre: str, r) -> dict:
    gold = q.docs_pertinents
    gold_fourni = [i for i, d in enumerate(r.sources, 1) if d in gold]
    valides = [c for c in r.citations if c in r.sources]
    repond = not r.abstention
    return {
        "qid": q.qid,
        "langue": q.langue,
        "origine": q.origine,
        "type": q.type,
        "split": q.split,
        "repondable": q.repondable,
        "motif": q.motif_non_repondable,
        "ordre": ordre,
        "abstention": r.abstention,
        "marqueur_present": r.marqueur_present,
        "marqueur_ambigu": r.marqueur_present and not r.abstention,
        "n_citations": len(r.citations),
        "sans_citation": repond and not r.citations,
        "hors_sources": bool(r.citations_hors_sources),
        "gold_dans_sources": bool(gold_fourni),
        "position_gold": gold_fourni[0] if gold_fourni else None,
        # nan quand la mesure n'a pas de sens (voir docstring du module)
        "cite_pertinent": (
            float(any(c in gold for c in valides))
            if q.repondable and gold_fourni
            else np.nan
        ),
        "fin_llm": r.fin_llm,
        "latence_llm_s": r.latence_llm_s,
        "depuis_cache": r.depuis_cache,
        "sources": " ".join(r.sources),
        "citations": " ".join(r.citations),
        "reponse": r.texte,
    }


def agreger(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(
        groupe=np.where(df.repondable, "repondable", "non_repondable") + "_" + df.langue
    )
    repond = d[~d.abstention]
    a = d.groupby(["ordre", "groupe"]).agg(
        n=("qid", "size"),
        abstention=("abstention", "mean"),
        marqueur_ambigu=("marqueur_ambigu", "mean"),
        gold_dans_sources=("gold_dans_sources", "mean"),
        cite_pertinent=("cite_pertinent", "mean"),
    )
    b = repond.groupby(["ordre", "groupe"]).agg(
        n_reponses=("qid", "size"),
        sans_citation=("sans_citation", "mean"),
        hors_sources=("hors_sources", "mean"),
    )
    return a.join(b).round(3).reset_index()


def comparer_ordres(df: pd.DataFrame) -> pd.DataFrame:
    """Extrémités − décroissant, apparié par question, sur les répondables."""
    lignes = []
    for langue in ("fr", "ar"):
        x = df[df.repondable & (df.langue == langue)]
        p = x.pivot(index="qid", columns="ordre")
        for m in ("cite_pertinent", "abstention"):
            ecart, bas, haut, n = diff_appariee(
                p[(m, "decroissant")].astype(float).to_numpy(),
                p[(m, "extremites")].astype(float).to_numpy(),
            )
            lignes.append(
                {
                    "langue": langue,
                    "metrique": m,
                    "ecart": round(ecart, 3),
                    "ic95": f"[{bas:+.3f} ; {haut:+.3f}]",
                    "n": n,
                }
            )
    return pd.DataFrame(lignes)


def journaliser(params: dict, df, agregats, ordres) -> None:
    import mlflow

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment("generation")
    with mlflow.start_run(run_name=params["nom"]):
        mlflow.log_params(params)
        for a in agregats.itertuples():
            for m in ("abstention", "cite_pertinent", "hors_sources", "sans_citation"):
                v = getattr(a, m)
                if pd.notna(v):
                    mlflow.log_metric(f"{m}_{a.groupe}_{a.ordre}", v)
        with tempfile.TemporaryDirectory() as d:
            df.to_csv(Path(d) / "par_question.csv", index=False, encoding="utf-8")
            agregats.to_csv(Path(d) / "agregats.csv", index=False, encoding="utf-8")
            if ordres is not None:
                ordres.to_csv(Path(d) / "ordres.csv", index=False, encoding="utf-8")
            mlflow.log_artifacts(d)


def main() -> None:
    import sys

    setup_logging()
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--n-par-langue", type=int, default=20)
    parser.add_argument("--ordres", default="decroissant,extremites")
    parser.add_argument("--sans-mlflow", action="store_true")
    args = parser.parse_args()
    ordres = args.ordres.split(",")

    settings = get_settings()
    questions = echantillon(args.split, args.n_par_langue)
    log.info("%s questions, ordres %s", len(questions), ordres)
    recherche = Recherche(cache_dir=settings.cache_dir)
    llm = ClientLLM(cache_dir=settings.cache_dir)
    sources = charger_sources()
    assistants = {
        o: Assistant(recherche, llm, ordre=o, sources=sources) for o in ordres
    }

    lignes, reponses = [], []
    for i, q in enumerate(questions, 1):
        resultats = recherche.classer(q.question, q.langue)
        for o in ordres:
            r = assistants[o].repondre(q.question, q.langue, resultats=resultats)
            lignes.append(ligne(q, o, r))
            reponses.append(
                {"qid": q.qid, "ordre": o, **asdict(r) | {"resultats": None}}
            )
        if i % 10 == 0:
            log.info("%s/%s questions", i, len(questions))

    df = pd.DataFrame(lignes)
    agregats = agreger(df)
    comparaison = comparer_ordres(df) if set(ORDRES) <= set(ordres) else None
    print(agregats.to_string(index=False))
    if comparaison is not None:
        print("\nExtrémités − décroissant (apparié) :")
        print(comparaison.to_string(index=False))
    sortie = Path("data/generation")
    sortie.mkdir(parents=True, exist_ok=True)
    with (sortie / f"reponses-{args.split}.jsonl").open("w", encoding="utf-8") as f:
        for r in reponses:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if not args.sans_mlflow:
        journaliser(
            {
                "nom": f"generation-{args.split}",
                "modele": llm.modele,
                "reflexion": llm.niveau_reflexion,
                "k_sources": K_SOURCES,
                "ordres": args.ordres,
                "split": args.split,
                "n_questions": len(questions),
                "n_par_langue": args.n_par_langue,
            },
            df,
            agregats,
            comparaison,
        )


if __name__ == "__main__":
    main()
