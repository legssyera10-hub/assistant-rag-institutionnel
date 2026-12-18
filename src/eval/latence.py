"""Latence par question, SANS cache : embedding de la question, recherche hybride,
puis reranking. Le cache disque fausserait la mesure (les scores déjà calculés
reviennent en quelques millisecondes).

Usage : python -m src.eval.latence [--n 20] [--n-candidats 10]
À lancer seul : un autre calcul en parallèle sur le CPU fausse les temps.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time

from src.eval.jeu import charger_jeu
from src.index import embeddings as emb
from src.retrieval import reranking
from src.retrieval.pipeline import N_CANDIDATS_RERANK, Recherche
from src.utils.logs import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--config", default="struct-v1")
    parser.add_argument("--morpho", default="D")
    parser.add_argument("--n-candidats", type=int, default=N_CANDIDATS_RERANK)
    args = parser.parse_args()

    questions = [q for q in charger_jeu() if q.repondable]
    echantillon = random.Random(0).sample(questions, args.n)
    seul = Recherche(args.config, args.morpho, 0, cache_dir=None)
    avec = Recherche(args.config, args.morpho, args.n_candidats, cache_dir=None)
    emb.charger_modele()
    reranking.charger_modele()  # chargements hors mesure

    t_seul, t_avec = [], []
    for q in echantillon:
        t0 = time.perf_counter()
        seul.classer(q.question, q.langue)
        t1 = time.perf_counter()
        avec.classer(q.question, q.langue)
        t2 = time.perf_counter()
        t_seul.append((t1 - t0) * 1000)
        t_avec.append((t2 - t1) * 1000)

    med_s, med_a = statistics.median(t_seul), statistics.median(t_avec)
    print(f"{args.n} questions, sans cache")
    print(f"hybride seul          : médiane {med_s:.0f} ms")
    print(
        f"hybride + reranking {args.n_candidats} : médiane {med_a:.0f} ms "
        f"(× {med_a / med_s:.1f})"
    )


if __name__ == "__main__":
    main()
