"""Juge NLI local : un passage implique-t-il une affirmation ?

Modèle : mDeBERTa-v3-base entraîné sur du NLI multilingue (2,7 M paires, dont
l'arabe et le français), 558 Mo sur disque, ~1,1 Go en mémoire. Option « NLI local »
du plan, préférée au juge LLM : pas de quota, déterministe, en cache (D-59).

Un article peut dépasser les 512 tokens que lit le modèle. Le passage est donc
découpé en fenêtres de phrases entières qui se chevauchent d'une phrase ; une
affirmation est soutenue si UNE fenêtre l'implique. Conséquence assumée : une
affirmation qui combine deux phrases éloignées de l'article peut être jugée non
soutenue (prudent : faux négatif plutôt que faux positif).

Garde-fou (D-60) : le NLI juge « quinze jours » impliqué par « quinze jours
ouvrables » (0,98, cas témoin du plan). En droit, la nature d'un délai change son
calcul ; une affirmation qui la perd est donc déclarée non soutenue, quel que soit
le score du modèle.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.utils.cache import cached_batch

log = logging.getLogger(__name__)

MODELE = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
REVISION = "b5113eb38ab63efdd7f280f8c144ea8b13f978ce"
MAX_TOKENS = 512
SEUIL = 0.5  # probabilité d'implication à partir de laquelle on dit « soutenue »
# Tokens de passage par fenêtre : les modèles NLI sont entraînés sur des prémisses
# d'une ou deux phrases ; une fenêtre longue dilue la phrase utile (D-60).
TAILLE_FENETRE: int | None = 128
# Fenêtres jugées par affirmation : les plus proches en mots. Sans ce filtre, une
# réponse coûte 3 à 14 s de calcul (mesuré) ; le NLI n'est utile que là où
# l'affirmation a des mots en commun avec le passage.
MAX_FENETRES: int | None = 4
_MOT = re.compile(r"\w+")


def _mots(texte: str) -> set[str]:
    return {m for m in _MOT.findall(texte.lower()) if len(m) > 2}


def preselection(fs: list[str], hypothese: str, k: int | None) -> list[str]:
    """Les k fenêtres partageant le plus de mots avec l'affirmation, dans leur
    ordre d'origine."""
    if k is None or len(fs) <= k:
        return fs
    h = _mots(hypothese)
    garder = sorted(range(len(fs)), key=lambda i: -len(h & _mots(fs[i])))[:k]
    return [fs[i] for i in sorted(garder)]


_PHRASE = re.compile(r"(?<=[.!?؟;؛:])\s+|\n+")

# Nature d'un délai : (unité, qualificatif) dans le passage ; l'affirmation qui
# garde l'unité doit garder le qualificatif.
_DELAI_FR = re.compile(
    r"\b(jours?|semaines?|mois|ans|années?)\s+"
    r"(ouvrables?|ouvrés?|francs?|calendaires?|calendrier)\b",
    re.I,
)
_DELAI_AR = re.compile(r"(يوما|يوم|أيام)\s+(عمل)")


def qualificatif_perdu(passage: str, affirmation: str) -> str | None:
    """Le qualificatif de délai du passage absent de l'affirmation qui parle de la
    même unité, ou None."""
    for regle in (_DELAI_FR, _DELAI_AR):
        for unite, qualificatif in regle.findall(passage):
            racine_unite = unite.lower().rstrip("s")[:4]
            racine_qualif = qualificatif.lower()[:6]
            a = affirmation.lower()
            if racine_unite in a and racine_qualif not in a:
                return f"{unite} {qualificatif}"
    return None


@lru_cache(maxsize=1)
def charger_modele():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    log.info("Chargement de %s @ %s", MODELE, REVISION[:8])
    tok = AutoTokenizer.from_pretrained(MODELE, revision=REVISION)
    mod = AutoModelForSequenceClassification.from_pretrained(
        MODELE, revision=REVISION, use_safetensors=True
    ).eval()
    etiquettes = {v.lower(): int(k) for k, v in mod.config.id2label.items()}
    return tok, mod, etiquettes


def _n_tokens(tok, texte: str) -> int:
    return len(tok(texte, add_special_tokens=False)["input_ids"])


def fenetres(
    premisse: str,
    hypothese: str,
    tok,
    max_tokens: int = MAX_TOKENS,
    taille: int | None = None,
):
    """Fenêtres de phrases entières tenant dans le modèle avec l'hypothèse. Une
    phrase trop longue à elle seule est coupée par mots."""
    budget = max_tokens - _n_tokens(tok, hypothese) - 4  # [CLS] [SEP] [SEP] marge
    if taille is not None:
        budget = min(budget, taille)
    if budget < 32:
        raise ValueError("Affirmation trop longue pour le modèle NLI")
    morceaux: list[tuple[str, int]] = []
    for p in (x.strip() for x in _PHRASE.split(premisse)):
        if not p:
            continue
        n = _n_tokens(tok, p)
        if n <= budget:
            morceaux.append((p, n))
            continue
        # phrase trop longue (textes arabes peu ponctués) : coupe par mots en
        # demi-fenêtres ; l'assemblage ci-dessous en met deux par fenêtre avec une
        # en commun, soit un chevauchement de moitié
        mots, courant = p.split(), []
        for mot in mots:
            courant.append(mot)
            if _n_tokens(tok, " ".join(courant)) > budget // 2:
                courant.pop()
                bloc = " ".join(courant)
                morceaux.append((bloc, _n_tokens(tok, bloc)))
                courant = [mot]
        if courant:
            bloc = " ".join(courant)
            morceaux.append((bloc, _n_tokens(tok, bloc)))
    if not morceaux:
        return []
    sorties, debut = [], 0
    while debut < len(morceaux):
        fin, total = debut, 0
        while fin < len(morceaux) and total + morceaux[fin][1] <= budget:
            total += morceaux[fin][1]
            fin += 1
        fin = max(fin, debut + 1)
        sorties.append(" ".join(m for m, _ in morceaux[debut:fin]))
        if fin >= len(morceaux):
            break
        debut = max(fin - 1, debut + 1)  # chevauchement d'une phrase
    return sorties


def _predire(paires: list[str], batch_size: int) -> list[list[float]]:
    import torch

    tok, mod, etiquettes = charger_modele()
    ordre = [
        etiquettes["entailment"],
        etiquettes["neutral"],
        etiquettes["contradiction"],
    ]
    sorties: list[list[float]] = []
    entrees = [json.loads(p) for p in paires]
    with torch.inference_mode():
        for i in range(0, len(entrees), batch_size):
            lot = entrees[i : i + batch_size]
            enc = tok(
                [p for p, _ in lot],
                [h for _, h in lot],
                return_tensors="pt",
                padding=True,
                truncation="only_first",
                max_length=MAX_TOKENS,
            )
            probas = torch.softmax(mod(**enc).logits, dim=-1)
            sorties += [[round(float(x[j]), 6) for j in ordre] for x in probas]
    return sorties


@dataclass(frozen=True)
class Jugement:
    soutenue: bool
    p_implication: float  # maximum sur les fenêtres
    p_contradiction: float  # dans la fenêtre retenue
    fenetre: str  # le passage qui soutient le mieux
    garde_fou: str | None = None  # qualificatif perdu, si le garde-fou a joué


class JugeNLI:
    def __init__(
        self,
        *,
        cache_dir: Path | None,
        seuil: float = SEUIL,
        taille_fenetre: int | None = TAILLE_FENETRE,
        max_fenetres: int | None = MAX_FENETRES,
        batch_size: int = 8,
    ):
        self.cache_dir, self.seuil, self.batch_size = cache_dir, seuil, batch_size
        self.taille_fenetre = taille_fenetre
        self.max_fenetres = max_fenetres

    def _probas(self, paires: list[str]) -> list[list[float]]:
        if self.cache_dir is None:
            return _predire(paires, self.batch_size)
        return cached_batch(
            f"nli/{MODELE}@{REVISION[:12]}",
            paires,
            lambda manquants: _predire(manquants, self.batch_size),
            root=self.cache_dir,
        )

    def juger(self, cas: list[tuple[str, str]]) -> list[Jugement]:
        """Pour chaque (passage, affirmation) : soutenue si une fenêtre du passage
        implique l'affirmation avec une probabilité ≥ seuil. Tous les cas sont
        envoyés au modèle en un seul lot."""
        tok, _, _ = charger_modele()
        par_cas = [
            preselection(
                fenetres(p, h, tok, taille=self.taille_fenetre), h, self.max_fenetres
            )
            or [""]
            for p, h in cas
        ]
        paires = [
            json.dumps([f, h], ensure_ascii=False)
            for fs, (_, h) in zip(par_cas, cas, strict=True)
            for f in fs
        ]
        probas = iter(self._probas(paires))
        jugements = []
        for fs, (_, h) in zip(par_cas, cas, strict=True):
            p = [next(probas) for _ in fs]
            i = max(range(len(fs)), key=lambda k: p[k][0])
            perdu = qualificatif_perdu(fs[i], h)
            soutenue = p[i][0] >= self.seuil and perdu is None
            jugements.append(Jugement(soutenue, p[i][0], p[i][2], fs[i], perdu))
        return jugements
