"""Évaluation de la génération ancrée (jour 6) : mesures automatiques, sans juge.

Pour chaque question, une seule recherche, puis une génération par ordre des
sources (décroissant / extrémités). Mesures :
- abstention (marqueur seul) et marqueur présent avec du texte (cas ambigu) ;
- citations hors sources : identifiant cité qui n'était pas fourni = invention ;
- citation pertinente : la réponse cite au moins un article de référence. Mesuré
  seulement quand un article de référence figurait parmi les sources : sinon le
  LLM ne peut pas le citer, et l'échec revient à la recherche.

La fidélité de chaque affirmation à sa source (NLI, juge) relève du jour 8.

Quota gratuit de Gemini : 20 appels par jour. L'évaluation s'étale donc sur
plusieurs jours (D-48) : chaque lancement fait les appels manquants jusqu'au quota,
les réponses obtenues restent en cache, et les résultats ne sont enregistrés dans
MLflow qu'une fois tout fait.

Usage : python -m src.eval.generation              # lot du jour
        python -m src.eval.generation --patienter  # idem, réessaie toutes les 30 min
                                                   # tant que Gemini est surchargé
        python -m src.eval.generation --etat       # avancement, sans aucun appel
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.comparer import diff_appariee
from src.eval.jeu import QuestionEval, charger_jeu
from src.generation.llm import ClientLLM, LLMIndisponible, PasEnCache, QuotaEpuise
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


def planifier(
    questions: list[QuestionEval], ordres: list[str], ordre_defaut: str
) -> list[tuple[QuestionEval, list[str]]]:
    """Appels à faire, dans l'ordre où les faire (D-48).

    - Répondables : tous les ordres (la comparaison des ordres porte sur elles).
    - Non répondables : l'ordre par défaut seulement (on y mesure l'abstention).
    - Tourniquet entre quatre groupes (répondables FR / AR, non répondables FR / AR),
      questions mélangées par une empreinte fixe de leur identifiant : si le quota
      coupe l'évaluation, ce qui est déjà fait reste équilibré entre les groupes.
    """
    groupes: dict[tuple[bool, str], list[QuestionEval]] = {}
    for q in sorted(
        questions, key=lambda q: hashlib.sha256(q.qid.encode()).hexdigest()
    ):
        groupes.setdefault((q.repondable, q.langue), []).append(q)
    ordre_groupes = [(True, "fr"), (True, "ar"), (False, "fr"), (False, "ar")]
    files = [groupes.get(g, []) for g in ordre_groupes]
    plan = []
    for i in range(max((len(f) for f in files), default=0)):
        for f in files:
            if i < len(f):
                q = f[i]
                plan.append((q, list(ordres) if q.repondable else [ordre_defaut]))
    return plan


@dataclass
class Passe:
    """Bilan d'un parcours du plan."""

    lignes: list = field(default_factory=list)
    reponses: list = field(default_factory=list)
    nouveaux: int = 0
    manquants: int = 0
    arret: str | None = None  # raison de l'arrêt des appels, None si aucun
    quota: bool = False  # l'arrêt vient du quota journalier (inutile de réessayer)


def parcourir(plan, recherche, assistants, llm) -> Passe:
    """Parcourt le plan : relit le cache et appelle Gemini pour ce qui manque."""
    p = Passe()
    for q, ordres_q in plan:
        resultats = recherche.classer(q.question, q.langue)
        faits = []
        for o in ordres_q:
            try:
                r = assistants[o].repondre(q.question, q.langue, resultats=resultats)
            except PasEnCache:
                p.manquants += 1
                continue
            except LLMIndisponible as e:
                # quota atteint ou Gemini surchargé : plus d'appel pour ce parcours,
                # mais les réponses déjà en cache plus loin dans le plan comptent
                # encore : on passe en lecture seule
                p.arret, p.quota = str(e), isinstance(e, QuotaEpuise)
                llm.hors_ligne = True
                p.manquants += 1
                continue
            p.nouveaux += not r.depuis_cache
            faits.append((o, r))
        if len(faits) == len(ordres_q):  # question complète seulement
            for o, r in faits:
                p.lignes.append(ligne(q, o, r))
                p.reponses.append(
                    {"qid": q.qid, "ordre": o, **asdict(r) | {"resultats": None}}
                )
    return p


def main() -> None:
    import sys

    setup_logging()
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--n-par-langue", type=int, default=20)
    parser.add_argument("--ordres", default="decroissant,extremites")
    parser.add_argument("--ordre-defaut", default="extremites")
    parser.add_argument(
        "--etat", action="store_true", help="avancement, sans aucun appel à l'API"
    )
    parser.add_argument("--sans-mlflow", action="store_true")
    parser.add_argument(
        "--patienter",
        nargs="?",
        type=float,
        const=30.0,
        default=None,
        metavar="MIN",
        help="si Gemini est surchargé, réessaie toutes les MIN minutes (30 par "
        "défaut) jusqu'au quota du jour ou à la fin du plan",
    )
    parser.add_argument(
        "--duree-max",
        type=float,
        default=12.0,
        metavar="H",
        help="avec --patienter : abandonne après H heures (12 par défaut)",
    )
    args = parser.parse_args()
    ordres = args.ordres.split(",")

    settings = get_settings()
    plan = planifier(
        echantillon(args.split, args.n_par_langue), ordres, args.ordre_defaut
    )
    n_appels = sum(len(o) for _, o in plan)
    log.info("%s questions, %s appels prévus", len(plan), n_appels)
    recherche = Recherche(cache_dir=settings.cache_dir)
    llm = ClientLLM(cache_dir=settings.cache_dir, hors_ligne=args.etat)
    sources = charger_sources()
    assistants = {
        o: Assistant(recherche, llm, ordre=o, sources=sources)
        for o in set(ordres) | {args.ordre_defaut}
    }

    debut = time.monotonic()
    nouveaux = 0
    while True:
        p = parcourir(plan, recherche, assistants, llm)
        nouveaux += p.nouveaux
        attente_s = (args.patienter or 0) * 60
        if (
            args.etat
            or not args.patienter
            or not p.arret
            or p.quota
            or time.monotonic() - debut + attente_s > args.duree_max * 3600
        ):
            break
        prochain = time.strftime("%H:%M", time.localtime(time.time() + attente_s))
        print(
            f"{p.arret}. {p.manquants} appels restants ; "
            f"nouvel essai à {prochain} (Ctrl+C pour arrêter)."
        )
        time.sleep(attente_s)
        llm.hors_ligne = False
    lignes, reponses, manquants, arret = p.lignes, p.reponses, p.manquants, p.arret

    n_completes = len({x["qid"] for x in lignes})
    print(
        f"\nAvancement : {n_appels - manquants}/{n_appels} appels "
        f"({nouveaux} nouveaux), {n_completes}/{len(plan)} questions complètes."
    )
    if arret:
        print(f"Arrêt : {arret}.")
    if manquants:
        print(
            f"Reste {manquants} appels, soit ~{-(-manquants // 20)} jour(s) à 20/jour."
        )
    if not lignes:
        return
    df = pd.DataFrame(lignes)
    agregats = agreger(df)
    complet = manquants == 0
    print("\n" + ("Résultats" if complet else "Résultats PROVISOIRES (partiels)"))
    print(agregats.to_string(index=False))
    comparaison = None
    if set(ORDRES) <= set(ordres) and df.repondable.any():
        comparaison = comparer_ordres(df[df.repondable])
        print("\nExtrémités − décroissant (apparié, répondables) :")
        print(comparaison.to_string(index=False))
    if not complet or args.etat:
        return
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
                "ordre_defaut": args.ordre_defaut,
                "split": args.split,
                "n_questions": len(plan),
                "n_appels": n_appels,
                "n_par_langue": args.n_par_langue,
            },
            df,
            agregats,
            comparaison,
        )


if __name__ == "__main__":
    main()
