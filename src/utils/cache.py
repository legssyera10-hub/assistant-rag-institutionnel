"""Cache disque des calculs coûteux (embeddings, appels LLM, jugements NLI).

Clé = SHA-256 de « namespace::payload ». Le namespace doit contenir le nom ET la
version du modèle (ex. "embed/intfloat/multilingual-e5-small@v1") : changer de modèle
change toutes les clés, on ne mélange jamais des sorties de deux modèles.

Deux pièges évités, propres à cette machine :
- encodage explicite UTF-8 : sous Windows, le défaut est cp1252 et le premier texte
  arabe ferait échouer l'écriture ;
- écriture atomique (fichier temporaire puis os.replace) : une interruption en plein
  run ne laisse jamais un JSON tronqué qui serait relu comme valide.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

log = logging.getLogger(__name__)


def cache_path(root: Path, namespace: str, payload: str) -> Path:
    """Chemin du fichier de cache. Répartition en sous-dossiers par les 2 premiers
    caractères du hash, pour ne pas avoir des dizaines de milliers de fichiers au même
    niveau."""
    h = hashlib.sha256(f"{namespace}::{payload}".encode()).hexdigest()
    # Le namespace peut contenir des « / » (nom de modèle Hugging Face) : on l'aplatit
    dossier = namespace.replace("/", "__").replace("@", "_at_")
    return root / dossier / h[:2] / f"{h}.json"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def cached(namespace: str, payload: str, compute: Callable[[], T], *, root: Path) -> T:
    """Retourne la valeur en cache, sinon la calcule, l'enregistre et la retourne.

    La valeur doit être sérialisable en JSON. Un fichier illisible (corrompu, édité à
    la main) est recalculé et réécrit plutôt que de faire échouer tout un run.
    """
    p = cache_path(root, namespace, payload)
    trouve, v = _lire(p)
    if trouve:
        return v
    v = compute()
    _write_atomic(p, json.dumps({"v": v}, ensure_ascii=False))
    return v


def _lire(p: Path) -> tuple[bool, object]:
    if p.exists():
        try:
            return True, json.loads(p.read_text(encoding="utf-8"))["v"]
        except (json.JSONDecodeError, KeyError) as e:
            log.warning("Cache illisible, recalcul : %s (%s)", p, e)
    return False, None


def cached_batch(
    namespace: str,
    payloads: list[str],
    compute_batch: Callable[[list[str]], list[T]],
    *,
    root: Path,
) -> list[T]:
    """Version par lots : un seul appel à `compute_batch`, pour les seuls payloads
    absents du cache (le modèle d'embedding est bien plus rapide par lots). Les
    doublons ne sont calculés qu'une fois. L'ordre de sortie suit `payloads`."""
    valeurs: dict[str, T] = {}
    manquants: list[str] = []
    for payload in dict.fromkeys(payloads):
        trouve, v = _lire(cache_path(root, namespace, payload))
        if trouve:
            valeurs[payload] = v
        else:
            manquants.append(payload)
    if manquants:
        calcules = compute_batch(manquants)
        if len(calcules) != len(manquants):
            raise ValueError(
                f"compute_batch a rendu {len(calcules)} valeurs pour "
                f"{len(manquants)} entrées"
            )
        for payload, v in zip(manquants, calcules, strict=True):
            _write_atomic(
                cache_path(root, namespace, payload),
                json.dumps({"v": v}, ensure_ascii=False),
            )
            valeurs[payload] = v
    log.debug(
        "Cache %s : %s trouvés, %s calculés", namespace, len(valeurs), len(manquants)
    )
    return [valeurs[p] for p in payloads]
