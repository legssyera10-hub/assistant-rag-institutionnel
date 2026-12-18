"""Assemblage du jeu d'évaluation à partir de trois origines.

1. Les questions des sources (corpus/extracted/questions_source.jsonl) : annotées par
   leurs auteurs, hors dépôt (licences des sources).
2. La validation manuelle des candidates `hors_corpus`
   (eval/validation_hors_corpus.jsonl,
   versionné) : une candidate n'entre dans le jeu que si elle est validée.
3. Les questions écrites à la main (eval/questions_manuelles.jsonl, versionné) :
   `hors_perimetre`, `piege`, et toute question répondable ajoutée par nous.

Le format est décrit dans eval/guide.md.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from src.ingestion.corpus import EXTRACTED

EVAL = Path("eval")
MOTIFS = ("hors_corpus", "hors_perimetre", "piege")
TYPES = (
    "factuelle",
    "multi_passages",
    "reformulee",
    "translingue",
    "non_repondable",
)


@dataclass(frozen=True)
class QuestionEval:
    qid: str
    question: str
    langue: str
    origine: str  # bsard, egylaw, manuelle
    type: str
    repondable: bool
    ancres: list[dict] = field(default_factory=list)  # [{"doc_id", "extrait"?}]
    reponse_ref: str | None = None
    motif_non_repondable: str | None = None
    # Questions manuelles : qui l'a écrite (seule valeur admise : "humain"),
    # quand, et pourquoi elle est non répondable (vérification faite)
    auteur: str | None = None
    date: str | None = None
    note: str | None = None

    @property
    def docs_pertinents(self) -> set[str]:
        return {a["doc_id"] for a in self.ancres}

    @property
    def split(self) -> str:
        """dev ou test, fixé par l'identifiant : ajouter des questions plus tard ne
        déplace jamais une question déjà classée (contrairement à un tirage
        aléatoire refait sur l'ensemble). Dev sert à calibrer, test à mesurer."""
        h = int(hashlib.sha256(self.qid.encode()).hexdigest(), 16)
        return "dev" if h % 2 == 0 else "test"


def _lire_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def valider(q: QuestionEval) -> None:
    """Cohérence d'une question : une erreur d'annotation doit casser tôt et
    clairement, pas fausser une métrique en silence."""
    if q.type not in TYPES:
        raise ValueError(f"{q.qid} : type inconnu {q.type!r}")
    if q.langue not in ("fr", "ar"):
        raise ValueError(f"{q.qid} : langue inconnue {q.langue!r}")
    if q.origine == "manuelle" and q.auteur != "humain":
        raise ValueError(f"{q.qid} : question manuelle sans auteur humain")
    if q.repondable:
        if not q.ancres:
            raise ValueError(f"{q.qid} : répondable sans ancre")
        if q.motif_non_repondable:
            raise ValueError(f"{q.qid} : répondable avec un motif de non-réponse")
    else:
        if q.ancres:
            raise ValueError(f"{q.qid} : non répondable avec des ancres")
        if q.motif_non_repondable not in MOTIFS:
            raise ValueError(f"{q.qid} : motif invalide {q.motif_non_repondable!r}")
        if q.type != "non_repondable":
            raise ValueError(f"{q.qid} : type doit être non_repondable")


def depuis_source(s: dict, validations: dict[str, dict]) -> QuestionEval | None:
    if s["statut"] == "hors_corpus_candidat":
        v = validations.get(s["qid"])
        if not v or v["verdict"] != "non_repondable":
            return None  # non validée, ou rejetée car le corpus y répond en partie
        return QuestionEval(
            qid=s["qid"],
            question=s["question"],
            langue=s["langue"],
            origine=s["source"],
            type="non_repondable",
            repondable=False,
            motif_non_repondable="hors_corpus",
        )
    return QuestionEval(
        qid=s["qid"],
        question=s["question"],
        langue=s["langue"],
        origine=s["source"],
        type="multi_passages" if len(s["ancres"]) > 1 else "factuelle",
        repondable=True,
        ancres=s["ancres"],
        reponse_ref=s["reponse_ref"],
    )


def charger_jeu(
    extracted: Path = EXTRACTED, eval_dir: Path = EVAL
) -> list[QuestionEval]:
    validations = {
        v["qid"]: v for v in _lire_jsonl(eval_dir / "validation_hors_corpus.jsonl")
    }
    jeu = [
        q
        for s in _lire_jsonl(extracted / "questions_source.jsonl")
        if (q := depuis_source(s, validations)) is not None
    ]
    jeu += [
        QuestionEval(origine="manuelle", **m)
        for m in _lire_jsonl(eval_dir / "questions_manuelles.jsonl")
    ]
    vus: set[str] = set()
    for q in jeu:
        valider(q)
        if q.qid in vus:
            raise ValueError(f"qid en double : {q.qid}")
        vus.add(q.qid)
    return etendre_ancres(jeu, _lire_jsonl(extracted / "documents.jsonl"))


MOTS_MIN_EXTRAIT = 5


def etendre_ancres(
    jeu: list[QuestionEval], documents: list[dict]
) -> list[QuestionEval]:
    """Un document qui contient l'extrait de réponse est pertinent, même s'il n'est
    pas celui que la source a annoté (D-36) : dans EgyLaw, 70 réponses sur 634
    figurent dans plusieurs extraits quasi identiques, et trouver l'un plutôt que
    l'autre ne doit pas compter comme une erreur.

    Seulement pour les extraits d'au moins 5 mots : une réponse courte (« لا يلزم »,
    « النيابة العامة ») se retrouve dans des extraits qui n'ont rien à voir.
    """
    from dataclasses import replace

    from src.ingestion.corpus import _normaliser_avec_carte

    textes: dict[str, list[tuple[str, str]]] = {}
    for d in documents:
        textes.setdefault(d["langue"], []).append(
            (d["doc_id"], _normaliser_avec_carte(d["texte"])[0])
        )
    sortie = []
    for q in jeu:
        nouvelles = []
        connus = q.docs_pertinents
        for a in q.ancres:
            extrait = _normaliser_avec_carte(a.get("extrait") or "")[0]
            if len(extrait.split()) < MOTS_MIN_EXTRAIT:
                continue
            for doc_id, texte in textes.get(q.langue, []):
                if doc_id not in connus and extrait in texte:
                    nouvelles.append({"doc_id": doc_id, "extrait": a["extrait"]})
                    connus = connus | {doc_id}
        sortie.append(replace(q, ancres=q.ancres + nouvelles) if nouvelles else q)
    return sortie
