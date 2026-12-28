"""The router behind a small web API, on this computer only."""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .router import Router


class Question(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Label(BaseModel):
    id: int
    label: str = Field(min_length=1, max_length=200)


def create(router: Router, site: Path | None = None) -> FastAPI:
    app = FastAPI(title="Escalate")

    @app.post("/api/route")
    def route(q: Question) -> dict:
        try:
            return router.route(q.text)
        except httpx.HTTPError as e:
            raise HTTPException(503, "The embedding model is not answering. Is Ollama on?") from e

    @app.post("/api/label")
    def label(x: Label) -> dict:
        if x.label not in router.classifier.model.classes_:
            raise HTTPException(422, "Unknown answer")
        try:
            return router.label(x.id, x.label)
        except KeyError as e:
            raise HTTPException(404, "No such question") from e
        except ValueError as e:
            raise HTTPException(409, "Already labelled") from e

    @app.get("/api/status")
    def status() -> dict:
        return router.status() | {"answers": router.classifier.model.classes_.tolist()}

    if site and (site / "index.html").exists():
        app.mount("/", StaticFiles(directory=site, html=True))
    return app
