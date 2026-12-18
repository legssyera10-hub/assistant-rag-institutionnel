"""Télécharge les sources du corpus dans corpus/raw/ et écrit corpus/manifest.json.

Le manifeste (versionné, contrairement aux fichiers) enregistre pour chaque fichier sa
source, sa révision, sa licence et son SHA-256, plus un hash global du corpus. Toute
mesure est rattachée à ce hash global : deux runs ne se comparent que s'il est égal.

Usage : python -m src.ingestion.telecharger
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.ingestion.sources import SOURCES, SourceHF
from src.utils.logs import setup_logging

log = logging.getLogger(__name__)

RAW = Path("corpus/raw")
MANIFESTE = Path("corpus/manifest.json")


def sha256_fichier(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def hash_corpus(fichiers: list[dict]) -> str:
    """Hash de l'ensemble, indépendant de l'ordre : chemins et hashes triés."""
    lignes = sorted(f"{f['chemin']}:{f['sha256']}" for f in fichiers)
    return hashlib.sha256("\n".join(lignes).encode()).hexdigest()


def telecharger_source(source: SourceHF, raw: Path = RAW) -> list[dict]:
    entrees = []
    for nom in source.fichiers:
        cible = raw / source.nom / nom
        if not cible.exists():
            log.info(
                "Téléchargement %s/%s @ %s", source.repo_id, nom, source.revision[:8]
            )
            tmp = hf_hub_download(
                repo_id=source.repo_id,
                filename=nom,
                repo_type="dataset",
                revision=source.revision,
            )
            cible.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp, cible)  # copie hors du cache HF : corpus autonome
        entrees.append(
            {
                "chemin": cible.relative_to(raw).as_posix(),
                "source": source.nom,
                "repo_id": source.repo_id,
                "revision": source.revision,
                "licence": source.licence,
                "langue": source.langue,
                "url": source.url,
                "octets": cible.stat().st_size,
                "sha256": sha256_fichier(cible),
            }
        )
    return entrees


def main() -> None:
    setup_logging()
    fichiers = [e for s in SOURCES for e in telecharger_source(s)]
    manifeste = {
        "hash_corpus": hash_corpus(fichiers),
        "genere_le": datetime.now(UTC).isoformat(timespec="seconds"),
        "fichiers": fichiers,
    }
    MANIFESTE.write_text(
        json.dumps(manifeste, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log.info(
        "Manifeste écrit : %s fichiers, hash %s",
        len(fichiers),
        manifeste["hash_corpus"][:12],
    )


if __name__ == "__main__":
    main()
