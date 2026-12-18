"""Décision d'abstention à l'exécution : calibrateur « multi » (D-50) et seuils par
langue (D-52), lus dans un fichier JSON produit par `python -m src.eval.abstention`.

JSON plutôt qu'un objet sérialisé (pickle / joblib) : le fichier est lisible, se
compare d'une version à l'autre, et le charger n'exécute aucun code.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from src.abstention.signaux import SIGNAUX

CHEMIN_DEFAUT = Path("data/abstention/decideur.json")


@dataclass(frozen=True)
class Decideur:
    moyennes: list[float]  # standardisation des entrées (StandardScaler)
    echelles: list[float]
    coefficients: list[float]  # régression logistique
    intercept: float
    seuils: dict[str, float]  # par langue ; +inf = toujours s'abstenir
    meta: dict  # risque cible, stratégie, empreinte du jeu, date…

    @classmethod
    def depuis_multi(cls, modele, seuils: dict[str, float], meta: dict) -> Decideur:
        """`modele` : un calibrateur `Multi` déjà appris."""
        scaler, logit = modele.m.named_steps.values()
        return cls(
            moyennes=[float(x) for x in scaler.mean_],
            echelles=[float(x) for x in scaler.scale_],
            coefficients=[float(x) for x in logit.coef_[0]],
            intercept=float(logit.intercept_[0]),
            seuils={k: float(v) for k, v in seuils.items()},
            meta=meta,
        )

    def confiance(self, signaux: dict[str, float], langue: str) -> float:
        """Probabilité calibrée de « réponse possible » (D-49)."""
        x = [signaux[s] for s in SIGNAUX] + [1.0 if langue == "ar" else 0.0]
        z = self.intercept + sum(
            c * (v - m) / e
            for c, v, m, e in zip(
                self.coefficients, x, self.moyennes, self.echelles, strict=True
            )
        )
        return 1 / (1 + math.exp(-z))

    def seuil(self, langue: str) -> float:
        return self.seuils.get(langue, math.inf)

    def ecrire(self, chemin: Path = CHEMIN_DEFAUT) -> None:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        # JSON n'a pas d'infini : un seuil infini (toujours s'abstenir) devient null
        d["seuils"] = {
            k: (None if math.isinf(v) else v) for k, v in self.seuils.items()
        }
        chemin.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def lire(cls, chemin: Path = CHEMIN_DEFAUT) -> Decideur:
        if not chemin.exists():
            raise FileNotFoundError(
                f"{chemin} absent : lancer `python -m src.eval.abstention` (jour 7)"
            )
        d = json.loads(chemin.read_text(encoding="utf-8"))
        d["seuils"] = {
            k: (math.inf if v is None else v) for k, v in d["seuils"].items()
        }
        return cls(**d)
