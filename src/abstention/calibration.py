"""Calibration : transformer un score en probabilité qui veut dire ce qu'elle dit
(« 0,8 » = juste 8 fois sur 10), et les mesures qui le vérifient.

Calibrateurs comparés (D-50) :
- brut : sigmoïde du score du cross-encodeur, sans apprentissage (référence
  « avant calibration ») ;
- platt : régression logistique sur le score ;
- isotone : fonction croissante en escalier apprise sur le score ;
- multi : régression logistique sur tous les signaux et la langue.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.abstention.signaux import SIGNAUX

# --- Calibrateurs ---------------------------------------------------------------------


def _x_multi(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [df[s].to_numpy(float) for s in SIGNAUX] + [(df.langue == "ar").to_numpy(float)]
    )


class Brut:
    def fit(self, df, y):
        return self

    def predict(self, df) -> np.ndarray:
        return 1 / (1 + np.exp(-df.score_top1.to_numpy(float)))


class Platt:
    def fit(self, df, y):
        self.m = LogisticRegression().fit(df[["score_top1"]].to_numpy(float), y)
        return self

    def predict(self, df) -> np.ndarray:
        return self.m.predict_proba(df[["score_top1"]].to_numpy(float))[:, 1]


class Isotone:
    def fit(self, df, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            df.score_top1.to_numpy(float), y
        )
        return self

    def predict(self, df) -> np.ndarray:
        return self.m.predict(df.score_top1.to_numpy(float))


class Multi:
    def fit(self, df, y):
        self.m = make_pipeline(StandardScaler(), LogisticRegression()).fit(
            _x_multi(df), y
        )
        return self

    def predict(self, df) -> np.ndarray:
        return self.m.predict_proba(_x_multi(df))[:, 1]


CALIBRATEURS = {"brut": Brut, "platt": Platt, "isotone": Isotone, "multi": Multi}


# --- Mesures --------------------------------------------------------------------------


def ece(probas, corrects, n_bins: int = 10) -> float:
    """Expected Calibration Error : écart moyen, pondéré par l'effectif de chaque
    tranche, entre confiance annoncée et taux de réussite réel. Tranches de largeur
    égale ; la première inclut 0 (la version du plan l'excluait, D-50)."""
    p, c = np.asarray(probas, float), np.asarray(corrects, float)
    tranche = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = tranche == b
        if m.any():
            total += m.mean() * abs(c[m].mean() - p[m].mean())
    return float(total)


def fiabilite(probas, corrects, n_bins: int = 10) -> pd.DataFrame:
    """Données du diagramme de fiabilité : par tranche, confiance moyenne annoncée,
    taux de réussite réel et effectif."""
    p, c = np.asarray(probas, float), np.asarray(corrects, float)
    tranche = np.minimum((p * n_bins).astype(int), n_bins - 1)
    lignes = [
        {"tranche": b, "confiance": p[m].mean(), "reussite": c[m].mean(), "n": m.sum()}
        for b in range(n_bins)
        if (m := tranche == b).any()
    ]
    return pd.DataFrame(lignes)


def brier(probas, corrects) -> float:
    p, c = np.asarray(probas, float), np.asarray(corrects, float)
    return float(np.mean((p - c) ** 2))


def auroc(probas, corrects) -> float:
    c = np.asarray(corrects)
    return float(roc_auc_score(c, probas)) if 0 < c.mean() < 1 else float("nan")


def risque_couverture(probas, corrects) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Questions triées par confiance décroissante ; pour chaque n : couverture
    (part des questions auxquelles on répond), risque (taux d'erreur parmi ces
    réponses) et seuil correspondant. Calcul cumulatif, sans boucle quadratique."""
    p, c = np.asarray(probas, float), np.asarray(corrects, float)
    ordre = np.argsort(-p, kind="stable")
    n = np.arange(1, len(p) + 1)
    couverture = n / len(p)
    risque = 1 - np.cumsum(c[ordre]) / n
    return couverture, risque, p[ordre]


def aurc(probas, corrects) -> float:
    """Aire sous la courbe risque-couverture : risque moyen sur toutes les
    couvertures. Plus bas = meilleur classement des questions par confiance."""
    return float(risque_couverture(probas, corrects)[1].mean())


def seuil_pour_risque(probas, corrects, risque_max: float) -> float:
    """Seuil donnant la plus grande couverture dont le risque ne dépasse pas
    `risque_max`. Les ex aequo de confiance sont pris ensemble (un seuil ne peut
    pas les séparer). Retourne +inf si aucun seuil ne convient (tout refuser)."""
    couverture, risque, seuils = risque_couverture(probas, corrects)
    # dernière occurrence de chaque valeur de seuil = tous les ex aequo inclus
    fin_groupe = np.r_[seuils[1:] != seuils[:-1], True]
    ok = fin_groupe & (risque <= risque_max)
    return float(seuils[ok][-1]) if ok.any() else float("inf")


def seuil_pour_non_repondables(probas_non_repondables, taux_max: float) -> float:
    """Plus petit seuil tel qu'au plus `taux_max` des questions non répondables
    reçoivent une réponse (confiance ≥ seuil). Sans non répondable : aucune
    contrainte (-inf)."""
    p = np.sort(np.asarray(probas_non_repondables, float))[::-1]
    if p.size == 0:
        return float("-inf")
    k = int(np.floor(taux_max * p.size))  # nombre de réponses tolérées
    if k >= p.size:
        return float("-inf")
    return float(np.nextafter(p[k], np.inf))  # juste au-dessus de la (k+1)-ième


def decision(probas, seuil: float) -> np.ndarray:
    """True = le système répond ; False = il s'abstient."""
    return np.asarray(probas, float) >= seuil


def ic_bootstrap(
    mesure, probas, corrects, *, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    p, c = np.asarray(probas, float), np.asarray(corrects, float)
    rng = np.random.default_rng(seed)
    valeurs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(p), len(p))
        valeurs.append(mesure(p[i], c[i]))
    bas, haut = np.nanquantile(valeurs, [0.025, 0.975])
    return float(bas), float(haut)
