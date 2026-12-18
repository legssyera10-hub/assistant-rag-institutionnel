"""Jour 7 — abstention et calibration, sur les signaux de la recherche (sans LLM).

1. Signaux et cible pour toutes les questions (répondables et non répondables).
2. Choix du calibrateur sur dev, par validation croisée (score de Brier).
3. Calibrateur réappris sur tout dev, puis mesuré sur test : ECE avant / après,
   Brier, AUROC, AURC, diagramme de fiabilité, courbe risque-couverture.
4. Seuils choisis sur dev pour plusieurs risques cibles, vérifiés sur test.
5. Grille des quatre cas sur test, au seuil retenu.

Le signal du LLM (marqueur INFORMATION_ABSENTE) sera ajouté quand l'évaluation de
la génération sera complète (D-48) : il ne couvre qu'un échantillon de dev.

Usage : python -m src.eval.abstention [--sans-mlflow]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.abstention import calibration as cal
from src.abstention.decision import Decideur
from src.abstention.signaux import reponse_possible, signaux
from src.eval.jeu import charger_jeu
from src.eval.recherche import empreinte_jeu
from src.generation.repondre import K_SOURCES
from src.retrieval.pipeline import N_CANDIDATS_RERANK, Recherche
from src.utils.config import get_settings
from src.utils.logs import setup_logging

log = logging.getLogger(__name__)

SORTIE = Path("data/abstention")
RISQUES_CIBLES = (0.05, 0.10, 0.20)
# Risque cible par langue (D-51, révisé D-58) : le français est relâché à 15 % car
# à 10 % il ne répond qu'à 4 % des questions sans tenir 10 % en réalité.
RISQUE_RETENU = {"fr": 0.15, "ar": 0.10}
STRATEGIE = "par_langue+non_rep"  # D-52
TAUX_NON_REP = 0.10  # part maximale de non répondables recevant une réponse
CRITERE = "brier"  # choix du calibrateur, fixé avant de voir les résultats (D-50)


def construire_signaux(config: str = "struct-v1", morpho: str = "D") -> pd.DataFrame:
    """Une ligne par question. Mis en cache sur disque : la recherche sur ~1 700
    questions prend plusieurs minutes. La clé couvre le jeu, la chaîne de recherche
    et le nombre de sources ; tout changement recalcule."""
    settings = get_settings()
    jeu = charger_jeu()
    cle = hashlib.sha256(
        json.dumps(
            [empreinte_jeu(jeu), config, morpho, N_CANDIDATS_RERANK, K_SOURCES]
        ).encode()
    ).hexdigest()[:16]
    chemin = SORTIE / f"signaux-{cle}.csv"
    if chemin.exists():
        return pd.read_csv(chemin)
    recherche = Recherche(config, morpho, cache_dir=settings.cache_dir)
    lignes = []
    for i, q in enumerate(jeu, 1):
        resultats = recherche.classer(q.question, q.langue)
        lignes.append(
            {
                "qid": q.qid,
                "langue": q.langue,
                "split": q.split,
                "origine": q.origine,
                "repondable": q.repondable,
                "motif": q.motif_non_repondable,
                "gold_dans_sources": reponse_possible(
                    True, q.docs_pertinents, resultats, K_SOURCES
                ),
                "y": int(
                    reponse_possible(
                        q.repondable, q.docs_pertinents, resultats, K_SOURCES
                    )
                ),
                **signaux(resultats),
            }
        )
        if i % 200 == 0:
            log.info("%s/%s questions", i, len(jeu))
    df = pd.DataFrame(lignes)
    SORTIE.mkdir(parents=True, exist_ok=True)
    df.to_csv(chemin, index=False, encoding="utf-8")
    return df


def mesures(p, y) -> dict[str, float]:
    return {
        "ece": cal.ece(p, y),
        "brier": cal.brier(p, y),
        "auroc": cal.auroc(p, y),
        "aurc": cal.aurc(p, y),
    }


def validation_croisee(dev: pd.DataFrame, n_plis: int = 5) -> pd.DataFrame:
    """Prédictions hors pli sur dev pour chaque calibrateur ; plis stratifiés sur
    (cible, langue) pour garder les proportions."""
    strates = dev.y.astype(str) + dev.langue
    plis = StratifiedKFold(n_plis, shuffle=True, random_state=0)
    lignes = []
    for nom, Cal in cal.CALIBRATEURS.items():
        p = np.zeros(len(dev))
        for app, val in plis.split(dev, strates):
            m = Cal().fit(dev.iloc[app], dev.y.iloc[app])
            p[val] = m.predict(dev.iloc[val])
        lignes.append({"calibrateur": nom, **mesures(p, dev.y)})
    return pd.DataFrame(lignes).round(4)


LANGUES = ("fr", "ar")


STRATEGIES = ("global", "par_langue", "par_langue+non_rep")


def seuils_appris(
    dev, p_dev, risque: float | dict[str, float], strategie: str
) -> dict[str, float]:
    """Seuils par langue, appris sur dev (D-52). `risque` : un taux commun ou un
    taux par langue (stratégies par langue seulement).

    - « global » (le plan) : un seul seuil tenant le risque cible en moyenne. Une
      langue facile peut masquer une langue difficile.
    - « par_langue » : chaque langue tient le risque cible séparément. Quand les non
      répondables sont rares (10 en arabe sur dev), tout répondre peut tenir le
      risque : le seuil descend et le système répond aux non répondables.
    - « par_langue+non_rep » : en plus, au plus TAUX_NON_REP des non répondables de
      la langue reçoivent une réponse. On garde le plus exigeant des deux seuils.
    """
    if strategie == "global":
        if isinstance(risque, dict):
            raise ValueError("stratégie globale : un seul risque cible")
        s = cal.seuil_pour_risque(p_dev, dev.y, risque)
        return {lg: s for lg in LANGUES}
    seuils = {}
    for lg in LANGUES:
        m = (dev.langue == lg).to_numpy()
        r = risque[lg] if isinstance(risque, dict) else risque
        s = cal.seuil_pour_risque(p_dev[m], dev.y[m], r)
        if strategie == "par_langue+non_rep":
            non_rep = m & ~dev.repondable.to_numpy()
            s = max(s, cal.seuil_pour_non_repondables(p_dev[non_rep], TAUX_NON_REP))
        seuils[lg] = s
    return seuils


def decider(df: pd.DataFrame, p, seuils: dict[str, float]) -> np.ndarray:
    s = df.langue.map(seuils).to_numpy(float)
    return np.asarray(p, float) >= s


def table_seuils(dev, p_dev, test, p_test) -> pd.DataFrame:
    lignes = []
    for strategie in STRATEGIES:
        for r in RISQUES_CIBLES:
            seuils = seuils_appris(dev, p_dev, r, strategie)
            repond = decider(test, p_test, seuils)
            for groupe, masque in [
                ("tout", np.ones(len(test), bool)),
                ("fr", (test.langue == "fr").to_numpy()),
                ("ar", (test.langue == "ar").to_numpy()),
            ]:
                rep = repond[masque]
                yt = test.y.to_numpy()[masque]
                nr = ~test.repondable.to_numpy()[masque]
                lignes.append(
                    {
                        "strategie": strategie,
                        "risque_cible": r,
                        "groupe": groupe,
                        "seuil": (
                            round(seuils[groupe], 4) if groupe in seuils else "-"
                        ),
                        "couverture_test": round(rep.mean(), 3),
                        "risque_test": (
                            round(1 - yt[rep].mean(), 3) if rep.any() else float("nan")
                        ),
                        "non_rep_repondues": f"{(rep & nr).sum()}/{nr.sum()}",
                        "n": int(masque.sum()),
                    }
                )
    return pd.DataFrame(lignes)


def grille(test: pd.DataFrame, repond: np.ndarray) -> pd.DataFrame:
    """Les quatre cas du plan, la colonne « répondable » étant scindée selon que la
    recherche a trouvé l'article ou non (répondre sans la source = réponse fausse
    ou vide ; s'abstenir dans ce cas est prudent, pas excessif)."""
    colonne = np.where(
        ~test.repondable,
        "non_repondable",
        np.where(
            test.gold_dans_sources,
            "repondable_source_trouvee",
            "repondable_source_manquee",
        ),
    )
    ligne = np.where(repond, "a_repondu", "s_est_abstenu")
    return pd.crosstab(
        pd.Series(ligne, name="decision"), pd.Series(colonne, name="cas")
    ).reindex(
        columns=[
            "repondable_source_trouvee",
            "repondable_source_manquee",
            "non_repondable",
        ],
        fill_value=0,
    )


def figures(test, p_brut, p_cal, nom_cal, dossier: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chemins = []
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="calibration parfaite")
    for nom, p, marqueur in [("brut", p_brut, "s"), (nom_cal, p_cal, "o")]:
        f = cal.fiabilite(p, test.y)
        ax.plot(
            f.confiance,
            f.reussite,
            marker=marqueur,
            label=f"{nom} (ECE {cal.ece(p, test.y):.3f})",
        )
    ax.set(
        xlabel="Confiance annoncée",
        ylabel="Taux de réponse possible observé",
        title="Diagramme de fiabilité (test)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(loc="upper left")
    chemins.append(dossier / "fiabilite.png")
    fig.savefig(chemins[-1], dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for groupe, masque in [
        ("tout", np.ones(len(test), bool)),
        ("fr", (test.langue == "fr").to_numpy()),
        ("ar", (test.langue == "ar").to_numpy()),
    ]:
        c, r, _ = cal.risque_couverture(p_cal[masque], test.y.to_numpy()[masque])
        ax.plot(c, r, label=f"{groupe} (AURC {r.mean():.3f})")
    for lg, r in RISQUE_RETENU.items():
        ax.axhline(r, ls=":", c="grey", lw=1, label=f"risque cible {lg} {r:.0%}")
    ax.set(
        xlabel="Couverture (part des questions auxquelles on répond)",
        ylabel="Risque (erreurs parmi les réponses)",
        title=f"Risque-couverture (test, {nom_cal})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    chemins.append(dossier / "risque_couverture.png")
    fig.savefig(chemins[-1], dpi=130, bbox_inches="tight")
    plt.close(fig)
    return chemins


def main() -> None:
    import sys

    setup_logging()
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--sans-mlflow", action="store_true")
    args = parser.parse_args()

    df = construire_signaux()
    dev, test = df[df.split == "dev"].reset_index(drop=True), df[
        df.split == "test"
    ].reset_index(drop=True)
    print("Cible « réponse possible » (part de 1) :")
    print(df.groupby(["split", "langue"]).y.agg(["mean", "size"]).round(3).to_string())

    cv = validation_croisee(dev)
    print("\nValidation croisée sur dev (5 plis) :")
    print(cv.to_string(index=False))
    candidats = cv[cv.calibrateur != "brut"]
    retenu = candidats.sort_values(CRITERE).iloc[0].calibrateur
    print(f"\nCalibrateur retenu ({CRITERE} minimal hors « brut ») : {retenu}")

    modeles = {n: C().fit(dev, dev.y) for n, C in cal.CALIBRATEURS.items()}
    p_test = {n: m.predict(test) for n, m in modeles.items()}
    lignes = []
    for n, p in p_test.items():
        bas, haut = cal.ic_bootstrap(cal.ece, p, test.y)
        lignes.append(
            {
                "calibrateur": n,
                **mesures(p, test.y),
                "ece_ic95": f"[{bas:.3f} ; {haut:.3f}]",
            }
        )
    res_test = pd.DataFrame(lignes).round(4)
    print("\nTest (calibrateurs appris sur tout dev) :")
    print(res_test.to_string(index=False))

    p_dev = modeles[retenu].predict(dev)
    seuils = table_seuils(dev, p_dev, test, p_test[retenu])
    print("\nSeuils choisis sur dev, vérifiés sur test :")
    print(seuils.to_string(index=False))

    par_langue = []
    for lg in LANGUES:
        m = (test.langue == lg).to_numpy()
        par_langue.append(
            {"langue": lg, **mesures(p_test[retenu][m], test.y.to_numpy()[m])}
        )
    par_langue = pd.DataFrame(par_langue).round(4)
    print(f"\nTest par langue ({retenu}) :")
    print(par_langue.to_string(index=False))

    seuils_retenus = seuils_appris(dev, p_dev, RISQUE_RETENU, STRATEGIE)
    repond = decider(test, p_test[retenu], seuils_retenus)
    if retenu == "multi":  # seul calibrateur exporté pour l'API (D-53)
        Decideur.depuis_multi(
            modeles["multi"],
            seuils_retenus,
            {
                "calibrateur": "multi",
                "risque_cible": RISQUE_RETENU,
                "strategie": STRATEGIE,
                "taux_non_rep": TAUX_NON_REP,
                "k_sources": K_SOURCES,
                "n_candidats_rerank": N_CANDIDATS_RERANK,
                "empreinte_jeu": empreinte_jeu(charger_jeu()),
            },
        ).ecrire()
        log.info("Décideur écrit dans data/abstention/decideur.json")
    s = seuils_retenus  # journalisé tel quel
    g = grille(test, repond)
    print(
        f"\nGrille des quatre cas (test, risque cible {RISQUE_RETENU}, "
        f"seuils {STRATEGIE} {seuils_retenus}) :"
    )
    print(g.to_string())
    for lg in LANGUES:
        m = (test.langue == lg).to_numpy()
        print(f"\n[{lg}]")
        print(grille(test[m].reset_index(drop=True), repond[m]).to_string())
    non_rep = test[~test.repondable]
    hall = repond[~test.repondable.to_numpy()]
    print(
        "\nNon répondables répondues (hallucinations possibles) : "
        f"{hall.sum()}/{len(non_rep)}"
    )
    print(
        non_rep.assign(repond=hall)
        .groupby("motif")
        .repond.agg(["sum", "size"])
        .to_string()
    )

    SORTIE.mkdir(parents=True, exist_ok=True)
    chemins = figures(test, p_test["brut"], p_test[retenu], retenu, SORTIE)
    print("\nFigures :", ", ".join(str(c) for c in chemins))

    if args.sans_mlflow:
        return
    import mlflow

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment("abstention")
    with mlflow.start_run(run_name=f"calibration-{retenu}"):
        mlflow.log_params(
            {
                "cible": f"repondable et reference dans les {K_SOURCES} sources",
                "calibrateur": retenu,
                "critere_choix": CRITERE,
                "risque_retenu": json.dumps(RISQUE_RETENU),
                "strategie": STRATEGIE,
                "seuils": json.dumps(s),
                "n_dev": len(dev),
                "n_test": len(test),
                "empreinte_jeu": empreinte_jeu(charger_jeu()),
            }
        )
        for r in res_test.itertuples():
            for m in ("ece", "brier", "auroc", "aurc"):
                mlflow.log_metric(f"{m}_{r.calibrateur}", getattr(r, m))
        with tempfile.TemporaryDirectory() as d:
            for nom, t in [
                ("cv_dev", cv),
                ("test", res_test),
                ("test_par_langue", par_langue),
                ("seuils", seuils),
            ]:
                t.to_csv(Path(d) / f"{nom}.csv", index=False, encoding="utf-8")
            g.to_csv(Path(d) / "grille.csv", encoding="utf-8")
            mlflow.log_artifacts(d)
        for c in chemins:
            mlflow.log_artifact(str(c))


if __name__ == "__main__":
    main()
