"""API HTTP de l'assistant.

Lancement : uvicorn src.api.app:app --port 8000
Interface web : http://localhost:8000  —  documentation : http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.api.schemas import Question, ReponseAPI
from src.api.service import Service
from src.utils.logs import setup_logging


@lru_cache(maxsize=1)
def get_service() -> Service:
    """Construit une seule fois (index, modèles : ~30 s au premier appel)."""
    return Service.depuis_config()


ServiceDep = Annotated[Service, Depends(get_service)]


@asynccontextmanager
async def demarrage(app: FastAPI):
    setup_logging()
    get_service()  # chargement au démarrage plutôt qu'à la première question
    yield


app = FastAPI(
    title="Assistant RAG institutionnel",
    description="Réponses sourcées en français et en arabe, ou abstention motivée.",
    version="0.1.0",
    lifespan=demarrage,
)

WEB = Path(__file__).resolve().parents[1] / "web"
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", include_in_schema=False)
def accueil():
    """Interface web (HTML, CSS et JavaScript sans étape de construction)."""
    return FileResponse(WEB / "index.html")


class Document(BaseModel):
    doc_id: str
    titre: str
    texte: str


class Sante(BaseModel):
    statut: str
    modele_llm: str
    seuils: dict[str, float | None]
    meta: dict


@app.post("/ask", response_model=ReponseAPI)
def ask(q: Question, service: ServiceDep):
    """Retourne soit une réponse avec ses sources et sa confiance, soit une
    abstention motivée avec les meilleurs passages trouvés.

    Fonction synchrone : FastAPI l'exécute dans un fil séparé, la recherche et
    l'appel au LLM ne bloquent pas le serveur."""
    return service.demander(q.question, q.langue)


@app.get("/documents/{doc_id}", response_model=Document)
def document(doc_id: str, service: ServiceDep):
    s = service.document(doc_id)
    if s is None:
        raise HTTPException(404, f"Document inconnu : {doc_id}")
    return Document(doc_id=s.doc_id, titre=s.titre, texte=s.texte)


@app.get("/sante", response_model=Sante)
def sante(service: ServiceDep):
    d = service.decideur
    return Sante(
        statut="ok",
        modele_llm=service.assistant.llm.modele,
        seuils={k: (None if v == float("inf") else v) for k, v in d.seuils.items()},
        meta=d.meta,
    )
