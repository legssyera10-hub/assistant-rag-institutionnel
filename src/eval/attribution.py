"""Vérification d'attribution (jour 8) : faithfulness automatique, cas témoins et
accord avec le jugement humain.

Les réponses évaluées sont celles de l'évaluation de la génération (D-48), relues
dans le cache du LLM : aucun appel à l'API. Tant que les lots quotidiens ne sont pas
finis, les résultats sont provisoires.

Annotation humaine (le vérificateur est jugé contre elle, pas l'inverse) :
- `data/attribution/fiche.md` : à lire, chaque réponse avec ses affirmations
  numérotées et le texte des articles cités ;
- `eval/attribution_manuelle.jsonl` : une ligne par affirmation, champ `soutenue` à
  remplir (true / false) par l'annotateur. Le verdict du vérificateur n'y figure
  pas, pour ne pas influencer le jugement. Relancer le script conserve les
  jugements déjà saisis.

Usage : python -m src.eval.attribution [--sans-mlflow]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from src.eval.generation import echantillon, planifier
from src.generation.llm import ClientLLM, PasEnCache
from src.generation.repondre import Assistant, charger_sources
from src.retrieval.pipeline import Recherche
from src.utils.config import get_settings
from src.utils.logs import setup_logging
from src.verification import nli
from src.verification.attribution import premisse, verifier
from src.verification.temoins import CAS_TEMOINS

log = logging.getLogger(__name__)

SORTIE = Path("data/attribution")
MANUELLE = Path("eval/attribution_manuelle.jsonl")
N_REPONSES_ANNOTEES = 40  # plan, jour 8


def identifiant(qid: str, ordre: str, texte: str) -> str:
    return hashlib.sha256(f"{qid}|{ordre}|{texte}".encode()).hexdigest()[:12]


def reponses_en_cache(settings) -> list[dict]:
    """Réponses non vides de l'évaluation de la génération déjà en cache."""
    plan = planifier(
        echantillon("dev", 20), ["decroissant", "extremites"], "extremites"
    )
    recherche = Recherche(cache_dir=settings.cache_dir)
    llm = ClientLLM(cache_dir=settings.cache_dir, hors_ligne=True)
    sources = charger_sources()
    assistants = {
        o: Assistant(recherche, llm, ordre=o, sources=sources)
        for o in ("decroissant", "extremites")
    }
    sortie = []
    for q, ordres in plan:
        resultats = None
        for o in ordres:
            try:
                if resultats is None:
                    resultats = recherche.classer(q.question, q.langue)
                r = assistants[o].repondre(q.question, q.langue, resultats=resultats)
            except PasEnCache:
                continue
            if r.abstention:
                continue
            sortie.append(
                {
                    "qid": q.qid,
                    "ordre": o,
                    "langue": q.langue,
                    "repondable": q.repondable,
                    "question": q.question,
                    "reponse": r.texte,
                    "fournies": {d: sources[d] for d in r.sources},
                }
            )
    return sortie


def temoins(juge) -> pd.DataFrame:
    jugements = juge.juger([(p, h) for p, h, _, _ in CAS_TEMOINS])
    return pd.DataFrame(
        {
            "nature": [c[3] for c in CAS_TEMOINS],
            "attendu": [c[2] for c in CAS_TEMOINS],
            "obtenu": [j.soutenue for j in jugements],
            "p_implication": [round(j.p_implication, 3) for j in jugements],
        }
    ).assign(correct=lambda d: d.attendu == d.obtenu)


def a_annoter(reponses: list[dict]) -> list[dict]:
    """Jusqu'à 40 réponses, une par question d'abord (ordre « extrémités », celui
    de l'API), puis l'autre ordre si les questions ne suffisent pas."""
    tri = sorted(reponses, key=lambda r: (r["ordre"] != "extremites", r["qid"]))
    vues, choisies = set(), []
    for r in tri:
        if r["qid"] not in vues:
            vues.add(r["qid"])
            choisies.append(r)
    for r in tri:
        if len(choisies) >= N_REPONSES_ANNOTEES:
            break
        if r not in choisies:
            choisies.append(r)
    return choisies[:N_REPONSES_ANNOTEES]


def ecrire_annotation(reponses: list[dict], lignes_auto: pd.DataFrame) -> pd.DataFrame:
    """Met à jour la fiche de lecture et le fichier d'annotation, en conservant les
    jugements déjà saisis. Retourne les annotations humaines remplies."""
    existantes = {}
    if MANUELLE.exists():
        for ligne in MANUELLE.read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                x = json.loads(ligne)
                existantes[x["id"]] = x
    choisies = a_annoter(reponses)
    fiche = [
        "# Fiche d'annotation : affirmations à juger",
        "",
        "Pour chaque affirmation, la question est : **le texte des articles cités "
        "suffit-il à l'affirmer ?** Oui → `true`, non (contredit, absent, nuance "
        "perdue) → `false`. Saisir le jugement dans `eval/attribution_manuelle.jsonl`.",
        "",
    ]
    nouvelles = []
    for n, r in enumerate(choisies, 1):
        auto = lignes_auto[
            (lignes_auto.qid == r["qid"]) & (lignes_auto.ordre == r["ordre"])
        ]
        fiche += [
            f"## Réponse {n} — {r['qid']} ({r['ordre']})",
            "",
            f"**Question :** {r['question']}",
            "",
            "**Réponse :**",
            "",
            *(f"> {x}" for x in r["reponse"].splitlines()),
            "",
        ]
        for a in auto.itertuples():
            fiche.append(f"- `{a.id}` — {a.affirmation}  ← cite {a.citations}")
            ligne = existantes.get(a.id) or {
                "id": a.id,
                "qid": r["qid"],
                "ordre": r["ordre"],
                "affirmation": a.affirmation,
                "citations": a.citations.split(),
                "soutenue": None,
                "auteur": "humain",
                "date": None,
                "note": "",
            }
            nouvelles.append(ligne)
        cites = sorted({c for a in auto.itertuples() for c in a.citations.split()})
        fiche += ["", "**Articles cités :**", ""]
        for c in cites:
            if c in r["fournies"]:
                fiche += [
                    f"`{c}`",
                    "",
                    "```text",
                    premisse((c,), r["fournies"]),
                    "```",
                    "",
                ]
            else:
                fiche += [f"`{c}` — non fourni au LLM (citation inventée)", ""]
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / "fiche.md").write_text("\n".join(fiche), encoding="utf-8")
    # on garde aussi les jugements saisis pour des affirmations sorties de la sélection
    ids = {x["id"] for x in nouvelles}
    gardees = nouvelles + [x for i, x in existantes.items() if i not in ids]
    MANUELLE.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in gardees),
        encoding="utf-8",
    )
    remplies = [x for x in gardees if isinstance(x.get("soutenue"), bool)]
    return pd.DataFrame(remplies)


def accord(humain: pd.DataFrame, auto: pd.DataFrame) -> dict | None:
    if humain.empty:
        return None
    m = humain[["id", "soutenue"]].merge(
        auto[["id", "soutenue", "p_implication"]], on="id", suffixes=("_h", "_a")
    )
    if m.empty:
        return None
    h, a = m.soutenue_h.astype(bool), m.soutenue_a.astype(bool)
    po = float((h == a).mean())
    pe = float(h.mean() * a.mean() + (1 - h.mean()) * (1 - a.mean()))
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {
        "n": len(m),
        "accord": round(po, 3),
        "kappa": round(kappa, 3),
        "faux_soutien": int((a & ~h).sum()),  # le juge valide ce que l'humain rejette
        "faux_rejet": int((~a & h).sum()),
        "faithfulness_humaine": round(float(h.mean()), 3),
        "faithfulness_auto": round(float(a.mean()), 3),
    }


def main() -> None:
    import sys

    setup_logging()
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--sans-mlflow", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    juge = nli.JugeNLI(cache_dir=settings.cache_dir)

    t = temoins(juge)
    print("Cas témoins :")
    print(t.to_string(index=False))
    print(f"→ {int(t.correct.sum())}/{len(t)} corrects")

    reponses = reponses_en_cache(settings)
    lignes = []
    par_reponse = []
    for r in reponses:
        att = verifier(r["reponse"], r["fournies"], juge)
        par_reponse.append(
            {
                "qid": r["qid"],
                "ordre": r["ordre"],
                "langue": r["langue"],
                "repondable": r["repondable"],
                "n_affirmations": len(att.affirmations),
                "faithfulness": att.faithfulness,
            }
        )
        for x in att.affirmations:
            lignes.append(
                {
                    "id": identifiant(r["qid"], r["ordre"], x.affirmation.texte),
                    "qid": r["qid"],
                    "ordre": r["ordre"],
                    "langue": r["langue"],
                    "affirmation": x.affirmation.texte,
                    "citations": " ".join(x.affirmation.citations),
                    "herite": x.affirmation.herite,
                    "motif": x.motif,
                    "soutenue": x.soutenue,
                    "p_implication": (
                        round(x.jugement.p_implication, 3) if x.jugement else None
                    ),
                    "p_contradiction": (
                        round(x.jugement.p_contradiction, 3) if x.jugement else None
                    ),
                }
            )
    auto = pd.DataFrame(lignes)
    rep = pd.DataFrame(par_reponse)
    if rep.empty:
        print(
            "\nAucune réponse en cache : lancer d'abord python -m src.eval.generation"
        )
        return
    print(
        f"\n{len(rep)} réponses, {len(auto)} affirmations "
        "(PROVISOIRE tant que D-48 n'est pas fini)"
    )
    resume = (
        rep.groupby(["langue", "ordre"])
        .agg(
            reponses=("qid", "size"),
            faithfulness=("faithfulness", "mean"),
            entierement_soutenues=("faithfulness", lambda s: (s == 1).mean()),
        )
        .round(3)
    )
    print(resume.to_string())
    print("\nAffirmations non soutenues :")
    print(
        auto[~auto.soutenue][
            ["qid", "ordre", "affirmation", "p_implication"]
        ].to_string(index=False, max_colwidth=90)
    )

    humain = ecrire_annotation(reponses, auto)
    print(f"\nFiche : {SORTIE / 'fiche.md'} ; annotation : {MANUELLE}")
    acc = accord(humain, auto)
    if acc is None:
        print("Accord humain / vérificateur : aucune annotation saisie pour l'instant.")
    else:
        print(f"Accord humain / vérificateur : {acc}")

    SORTIE.mkdir(parents=True, exist_ok=True)
    auto.to_csv(SORTIE / "affirmations.csv", index=False, encoding="utf-8")
    if args.sans_mlflow:
        return
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("attribution")
    with mlflow.start_run(run_name=f"nli-{date.today().isoformat()}"):
        mlflow.log_params(
            {
                "juge": f"{nli.MODELE}@{nli.REVISION[:12]}",
                "seuil": nli.SEUIL,
                "decomposition": "regles (phrases, puces)",
                "n_reponses": len(rep),
                "provisoire": True,
            }
        )
        mlflow.log_metrics(
            {
                "temoins_corrects": float(t.correct.mean()),
                "faithfulness_moyenne": float(rep.faithfulness.mean()),
                "n_affirmations": len(auto),
                **({f"accord_{k}": v for k, v in acc.items()} if acc else {}),
            }
        )
        with tempfile.TemporaryDirectory() as d:
            t.to_csv(Path(d) / "temoins.csv", index=False, encoding="utf-8")
            rep.to_csv(Path(d) / "reponses.csv", index=False, encoding="utf-8")
            mlflow.log_artifacts(d)
        mlflow.log_artifact(str(SORTIE / "affirmations.csv"))


if __name__ == "__main__":
    main()
