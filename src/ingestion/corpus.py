"""Adaptateurs de source : fichiers bruts → documents et questions au format commun.

Chaque source a son adaptateur (`charger_bsard`, `charger_egylaw`) ; tout le reste du
système ne lit que la sortie commune, écrite une fois dans corpus/extracted/ :

- documents.jsonl        : un document par ligne (texte original, jamais normalisé ici)
- questions_source.jsonl : les questions fournies par les sources, avec leurs ancres

Une ancre désigne la réponse de façon stable, indépendante du découpage (D-05) :
un `doc_id`, et pour EgyLaw l'extrait littéral de la réponse dans ce document.

Usage : python -m src.ingestion.corpus
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from src.utils.logs import setup_logging

log = logging.getLogger(__name__)

RAW = Path("corpus/raw")
EXTRACTED = Path("corpus/extracted")
RAPPORT = Path("corpus/extraction.json")

# Sous-ensemble de BSARD retenu (D-24) : les 7 codes qui portent le plus de questions
CODES_BSARD: tuple[str, ...] = (
    "Code Civil",
    "Code Judiciaire",
    "Code Bruxellois du Logement",
    "Code Pénal",
    "Code d'Instruction Criminelle",
    "Code Wallon de l'Habitation Durable",
    "Code de la Nationalité Belge",
)


@dataclass
class Document:
    doc_id: str
    source: str
    langue: str
    titre: str
    section: str | None
    texte: str
    meta: dict = field(default_factory=dict)


@dataclass
class QuestionSource:
    qid: str
    source: str
    langue: str
    question: str
    # "repondable" ou "hors_corpus_candidat" (à valider à la main avant usage)
    statut: str
    ancres: list[dict]
    reponse_ref: str | None = None
    meta: dict = field(default_factory=dict)


# --- BSARD -------------------------------------------------------------------------


def charger_bsard(
    raw: Path = RAW, codes: tuple[str, ...] = CODES_BSARD
) -> tuple[list[Document], list[QuestionSource], dict]:
    articles = pd.read_csv(raw / "bsard" / "articles.csv")
    code_de = articles.set_index("id")["code"].to_dict()
    gardes = articles[articles["code"].isin(codes)]

    docs = [
        Document(
            doc_id=f"bsard:{a.id}",
            source="bsard",
            langue="fr",
            titre=a.reference,
            section=a.description if isinstance(a.description, str) else None,
            texte=a.article,
            meta={"code": a.code},
        )
        for a in gardes.itertuples()
    ]

    questions = pd.concat(
        pd.read_csv(raw / "bsard" / f"questions_{s}.csv").assign(split=s)
        for s in ("train", "test")
    )
    # 76 questions apparaissent deux fois : on fusionne, en gardant l'union des
    # articles annotés (les deux annotations viennent des juristes de la source)
    fusion: dict[str, dict] = {}
    for q in questions.itertuples():
        ids = [int(x) for x in str(q.article_ids).split(",")]
        cle = " ".join(q.question.split())
        if cle in fusion:
            fusion[cle]["ids"] |= set(ids)
            fusion[cle]["ids_source"].append(int(q.id))
        else:
            fusion[cle] = {
                "q": q,
                "ids": set(ids),
                "ids_source": [int(q.id)],
            }

    sortie, stats = [], Counter(doublons_fusionnes=len(questions) - len(fusion))
    gardes_set = set(codes)
    for cle, f in fusion.items():
        dedans = [i for i in f["ids"] if code_de[i] in gardes_set]
        if len(dedans) == len(f["ids"]):
            statut = "repondable"
        elif not dedans:
            statut = "hors_corpus_candidat"
        else:
            stats["mixtes_ecartees"] += 1  # en partie seulement dans le corpus
            continue
        stats[statut] += 1
        q = f["q"]
        sortie.append(
            QuestionSource(
                qid=f"bsard:{f['ids_source'][0]}",
                source="bsard",
                langue="fr",
                question=cle,
                statut=statut,
                # hors corpus : on garde les articles d'origine en méta, pour la
                # vérification manuelle, mais aucune ancre (rien à retrouver)
                ancres=[{"doc_id": f"bsard:{i}"} for i in sorted(dedans)],
                meta={
                    "split_source": q.split,
                    "ids_source": f["ids_source"],
                    "categorie": q.category,
                    "sous_categorie": q.subcategory,
                    "codes_origine": sorted({code_de[i] for i in f["ids"]}),
                },
            )
        )
    return docs, sortie, dict(stats)


# --- EgyLaw-Squad --------------------------------------------------------------------

_ALEF = str.maketrans("أإآٱى", "اااا" + "ي")


def _normaliser_avec_carte(texte: str) -> tuple[str, list[int]]:
    """Normalisation légère (alef, ya, espaces) qui garde, pour chaque caractère du
    texte normalisé, sa position dans l'original. Sert seulement à *retrouver* une
    réponse ; l'extrait conservé est toujours celui du texte original."""
    sortie, carte, espace = [], [], False
    for i, c in enumerate(texte.translate(_ALEF)):
        if c.isspace():
            if espace or not sortie:
                continue
            c, espace = " ", True
        else:
            espace = False
        sortie.append(c)
        carte.append(i)
    while sortie and sortie[-1] == " ":
        sortie.pop()
        carte.pop()
    return "".join(sortie), carte


def localiser(extrait: str, contexte: str) -> tuple[int, int] | None:
    """Position (début, fin) de l'extrait dans le contexte original, ou None."""
    i = contexte.find(extrait)
    if i >= 0:
        return i, i + len(extrait)
    n_ext, _ = _normaliser_avec_carte(extrait)
    n_ctx, carte = _normaliser_avec_carte(contexte)
    j = n_ctx.find(n_ext) if n_ext else -1
    if j < 0:
        return None
    return carte[j], carte[j + len(n_ext) - 1] + 1


def _id_court(*parties: str) -> str:
    return hashlib.sha256("\x1f".join(parties).encode()).hexdigest()[:12]


def charger_egylaw(
    raw: Path = RAW,
) -> tuple[list[Document], list[QuestionSource], dict]:
    df = pd.concat(
        pd.read_parquet(raw / "egylaw" / "data" / f"{s}-00000-of-00001.parquet").assign(
            split=s
        )
        for s in ("train", "validation")
    )
    docs: dict[str, Document] = {}
    questions: dict[str, QuestionSource] = {}
    stats = Counter()
    for r in df.itertuples():
        doc_id = f"egylaw:{_id_court(r.context)}"
        if doc_id not in docs:
            docs[doc_id] = Document(
                doc_id=doc_id,
                source="egylaw",
                langue="ar",
                titre=f"Statut personnel (Égypte) — extrait {doc_id[-6:]}",
                section=None,
                texte=r.context,
            )
        qid = f"egylaw:{_id_court(r.question, r.context)}"
        if qid in questions:
            stats["doublons_ecartes"] += 1
            continue
        reponse = r.answers["text"][0]
        pos = localiser(reponse, r.context)
        if pos is None:
            stats["reponse_introuvable_ecartee"] += 1
            continue
        debut, fin = pos
        stats["repondable"] += 1
        questions[qid] = QuestionSource(
            qid=qid,
            source="egylaw",
            langue="ar",
            question=r.question.strip(),
            statut="repondable",
            ancres=[{"doc_id": doc_id, "extrait": r.context[debut:fin]}],
            reponse_ref=r.context[debut:fin],
            meta={"split_source": r.split, "id_source": int(r.id)},
        )
    return list(docs.values()), list(questions.values()), dict(stats)


# --- Écriture immuable -------------------------------------------------------------


def _jsonl(objets) -> str:
    return "".join(json.dumps(asdict(o), ensure_ascii=False) + "\n" for o in objets)


def ecrire_immuable(path: Path, contenu: str) -> str:
    """Écrit le fichier s'il n'existe pas ; s'il existe, il doit être identique.

    Le texte extrait ne change jamais en silence : si le code d'extraction produit
    autre chose qu'avant, c'est une décision à prendre (supprimer le fichier, noter
    le nouveau hash du corpus, invalider les mesures), pas un effet de bord.
    """
    sha = hashlib.sha256(contenu.encode()).hexdigest()
    if path.exists():
        ancien = hashlib.sha256(path.read_bytes()).hexdigest()
        if ancien != sha:
            raise RuntimeError(
                f"{path} existe avec un contenu différent : extraction modifiée. "
                "Supprimer le fichier en connaissance de cause (mesures à refaire)."
            )
        return sha
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contenu.encode())
    return sha


def main() -> None:
    setup_logging()
    docs, questions, stats = [], [], {}
    for nom, charger in (("bsard", charger_bsard), ("egylaw", charger_egylaw)):
        d, q, s = charger()
        docs += d
        questions += q
        stats[nom] = {"documents": len(d), **s}
        log.info("%s : %s documents, %s", nom, len(d), s)

    rapport = {
        "codes_bsard": list(CODES_BSARD),
        "statistiques": stats,
        "sha256": {
            "documents.jsonl": ecrire_immuable(
                EXTRACTED / "documents.jsonl", _jsonl(docs)
            ),
            "questions_source.jsonl": ecrire_immuable(
                EXTRACTED / "questions_source.jsonl", _jsonl(questions)
            ),
        },
    }
    RAPPORT.write_text(
        json.dumps(rapport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log.info("Corpus extrait : %s documents, %s questions", len(docs), len(questions))


if __name__ == "__main__":
    main()
