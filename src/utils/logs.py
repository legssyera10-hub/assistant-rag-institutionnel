"""Journalisation uniforme pour les scripts du projet."""

from __future__ import annotations

import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    # La console Windows est en cp1252 : sans ça, accents et arabe sont illisibles, et
    # MLflow plante en fin de run en écrivant un emoji sur stdout
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
