"""Normalisation du texte pour la recherche lexicale (colonne `texte_norm`).

On cherche sur le texte normalisé, on affiche toujours l'original. La recherche dense
(e5) reçoit l'original : le modèle a été entraîné sur du texte naturel.

Les options arabes sont des paramètres, pas des choix figés : leur effet est mesuré
dans l'expérience morphologique (jour 5) au lieu d'être décidé à l'aveugle.
"""

from __future__ import annotations

import re
import unicodedata

# --- Français ------------------------------------------------------------------------

# Paragraphes collés par la source (D-26) : « légal.B. § 1er. » → « légal. B. § 1er. »
_COLLE = re.compile(r"([.;:])(?=[A-ZÀ-Ý§])")
_ESPACES = re.compile(r"\s+")


def _sans_accents(t: str) -> str:
    # Les chemins de section de BSARD n'ont pas d'accents alors que les articles en
    # ont, et un utilisateur en oublie souvent : on replie des deux côtés.
    return "".join(
        c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn"
    )


def normaliser_fr(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)
    t = _COLLE.sub(r"\1 ", t)
    t = _sans_accents(t.lower())
    t = t.replace("’", "'")
    return _ESPACES.sub(" ", t).strip()


# --- Arabe ---------------------------------------------------------------------------

DIACRITIQUES = re.compile(r"[ً-ٰٟ]")  # harakat, tanwin, shadda, sukun
TATWEEL = re.compile(r"ـ")
ALEF = re.compile(r"[آأإٱ]")  # آ أ إ ٱ
CHIFFRES_AR = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normaliser_ar(
    t: str,
    *,
    alef: bool = True,
    diacritiques: bool = True,
    fold_ya: bool = True,
    fold_ta_marbuta: bool = False,
) -> str:
    """Normalisation orthographique de l'arabe. Les quatre options correspondent aux
    configurations de l'expérience morphologique ; la racinisation (configuration D)
    est appliquée plus tard, au moment de construire l'index lexical."""
    t = unicodedata.normalize("NFKC", t)
    if diacritiques:
        t = DIACRITIQUES.sub("", t)
        t = TATWEEL.sub("", t)
    if alef:
        t = ALEF.sub("ا", t)  # → ا
    if fold_ya:
        t = t.replace("ى", "ي")  # ى → ي
    if fold_ta_marbuta:
        t = t.replace("ة", "ه")  # ة → ه (contesté : rappel ↑, précision ↓)
    t = t.translate(CHIFFRES_AR)
    return _ESPACES.sub(" ", t).strip()


def normaliser(t: str, langue: str) -> str:
    """Normalisation par défaut (configuration B de l'expérience morphologique)."""
    if langue == "ar":
        return normaliser_ar(t)
    if langue == "fr":
        return normaliser_fr(t)
    raise ValueError(f"Langue non prise en charge : {langue!r}")
