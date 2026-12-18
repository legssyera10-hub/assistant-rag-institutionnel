"""Comparaison appariée de deux runs : la différence est calculée question par question.

Deux méthodes évaluées sur les mêmes questions ne sont pas deux échantillons
indépendants : comparer leurs intervalles de confiance séparés est trop prudent (et
parfois trompeur). Le bootstrap apparié rééchantillonne les questions et mesure
directement l'écart. Un écart dont l'intervalle contient 0 n'est pas établi.

Usage : python -m src.eval.comparer bm25-A bm25-B --groupe ar [--metrique mrr]
        python -m src.eval.comparer --rapport-jour5
"""

from __future__ import annotations

import argparse
import tempfile

import numpy as np
import pandas as pd

from src.utils.config import get_settings


def diff_appariee(
    a: np.ndarray, b: np.ndarray, *, n_boot: int = 5000, seed: int = 0
) -> tuple[float, float, float, int]:
    """Moyenne de (b - a) et IC 95 % bootstrap apparié ; nan ignorés des deux côtés.
    Retourne (écart, borne basse, borne haute, n)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    garde = ~(np.isnan(a) | np.isnan(b))
    d = b[garde] - a[garde]
    if d.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    tirages = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    bas, haut = np.quantile(tirages, [0.025, 0.975])
    return float(d.mean()), float(bas), float(haut), int(d.size)


def charger_run(nom: str, experience: str = "recherche") -> pd.DataFrame:
    """Résultats par question du run le plus récent portant ce nom."""
    import mlflow

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experience)
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string=(
            f"attributes.run_name = '{nom}' AND attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(f"Aucun run terminé nommé {nom!r}")
    with tempfile.TemporaryDirectory() as d:
        chemin = client.download_artifacts(runs[0].info.run_id, "par_question.csv", d)
        return pd.read_csv(chemin).set_index("qid")


def comparer(
    a: pd.DataFrame, b: pd.DataFrame, metrique: str, groupe: str, split: str = "tout"
) -> tuple[float, float, float, int]:
    if groupe != "tout":
        a, b = a[a.langue == groupe], b[b.langue == groupe]
    if split != "tout":  # décider sur dev, confirmer sur test
        a, b = a[a.split == split], b[b.split == split]
    communes = a.index.intersection(b.index)
    if len(communes) != len(a) or len(communes) != len(b):
        raise ValueError("Les deux runs n'ont pas été évalués sur les mêmes questions")
    return diff_appariee(a.loc[communes, metrique], b.loc[communes, metrique])


RAPPORT_JOUR5 = [
    ("dense", "bm25-B", "fr"),
    ("dense", "bm25-B", "ar"),
    ("dense", "hybride-B", "fr"),
    ("dense", "hybride-B", "ar"),
    ("bm25-B", "hybride-B", "fr"),
    ("bm25-B", "hybride-B", "ar"),
    ("bm25-A", "bm25-B", "ar"),
    ("bm25-B", "bm25-C", "ar"),
    ("bm25-B", "bm25-D", "ar"),
    ("bm25-B", "bm25-E", "ar"),
    ("bm25-D", "bm25-E", "ar"),
]


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--groupe", default="tout")
    parser.add_argument("--metrique", default="mrr")
    parser.add_argument("--split", choices=["dev", "test", "tout"], default="tout")
    parser.add_argument("--rapport-jour5", action="store_true")
    parser.add_argument("--rapport-rerank", action="store_true")
    parser.add_argument("--n-candidats", type=int, default=10)
    args = parser.parse_args()

    if args.rapport_jour5:
        paires = [(a, b, g, "tout") for a, b, g in RAPPORT_JOUR5]
    elif args.rapport_rerank:
        r = f"hybride-D-rerank{args.n_candidats}"
        paires = [("hybride-D", r, g, s) for s in ("dev", "test") for g in ("fr", "ar")]
    else:
        paires = [(args.a, args.b, args.groupe, args.split)]
    rapport = args.rapport_jour5 or args.rapport_rerank
    cache: dict[str, pd.DataFrame] = {}
    lignes = []
    for a, b, groupe, split in paires:
        for nom in (a, b):
            if nom not in cache:
                cache[nom] = charger_run(nom)
        for m in ("hit_5", "mrr") if rapport else (args.metrique,):
            ecart, bas, haut, n = comparer(cache[a], cache[b], m, groupe, split)
            lignes.append(
                {
                    "comparaison": f"{b} − {a}",
                    "split": split,
                    "groupe": groupe,
                    "metrique": m,
                    "ecart": round(ecart, 3),
                    "ic95": f"[{bas:+.3f} ; {haut:+.3f}]",
                    "n": n,
                    "etabli": "oui" if bas > 0 or haut < 0 else "non",
                }
            )
    print(pd.DataFrame(lignes).to_string(index=False))


if __name__ == "__main__":
    main()
