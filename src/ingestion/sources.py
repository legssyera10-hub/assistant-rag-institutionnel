"""Sources du corpus de test, figées à une révision précise du Hub Hugging Face.

Corpus provisoire, choisi pour développer et mesurer le système avant d'avoir le
corpus institutionnel définitif (voir docs/decisions.md, D-20). Changer de corpus =
ajouter une source ici et un adaptateur, le reste du système ne change pas.

La révision est le hash du commit du dépôt Hugging Face : un auteur qui met à jour son
jeu de données ne modifie pas silencieusement notre corpus.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceHF:
    nom: str
    repo_id: str
    revision: str
    fichiers: tuple[str, ...]
    licence: str
    langue: str
    url: str


SOURCES: tuple[SourceHF, ...] = (
    SourceHF(
        nom="bsard",
        repo_id="maastrichtlawtech/bsard",
        revision="f3ca6a396a47c4a3afd26b766b5abc0a56bb4205",
        fichiers=(
            "articles.csv",
            "questions_train.csv",
            "questions_test.csv",
            "LICENSE.txt",
        ),
        licence="cc-by-nc-sa-4.0",
        langue="fr",
        url="https://huggingface.co/datasets/maastrichtlawtech/bsard",
    ),
    SourceHF(
        nom="egylaw",
        repo_id="BoodyAhmedHamdy/EgyLaw-Squad",
        revision="6bdb4411b4208850eaebad746499b12b1e0e5723",
        fichiers=(
            "data/train-00000-of-00001.parquet",
            "data/validation-00000-of-00001.parquet",
        ),
        licence="mit",
        langue="ar",
        url="https://huggingface.co/datasets/BoodyAhmedHamdy/EgyLaw-Squad",
    ),
)
