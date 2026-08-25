"""FastAPI routes for cards, triage, health, and the self-heal demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rxsafety.engine import SAMPLE_DRUGS, SafetyEngine
from rxsafety.httputil import live_enabled
from rxsafety.models import DISCLAIMER
from rxsafety.paths import WEB_DIR, data_dir
from rxsafety.sources.base import SourceError

_ENGINE: SafetyEngine | None = None


class TriageBody(BaseModel):
    drug: str | None = None
    drugs: list[str] | None = None
    prescription: str | None = None
    patient_meds: list[str] = Field(default_factory=list)
    live: bool | None = None


def get_engine(*, live: bool | None = None, data_path: Path | None = None) -> SafetyEngine:
    global _ENGINE
    if _ENGINE is None or (live is not None and _ENGINE.live != live_enabled(live)):
        _ENGINE = SafetyEngine(live=live, data_dir=data_path)
    return _ENGINE


def reset_engine() -> None:
    global _ENGINE
    _ENGINE = None


def create_app(*, data_path: Path | None = None, engine: SafetyEngine | None = None) -> FastAPI:
    app = FastAPI(
        title="rxsafety",
        description=DISCLAIMER,
        version="0.1.0",
    )
    if engine is not None:
        global _ENGINE
        _ENGINE = engine

    @app.middleware("http")
    async def remember_data_dir(request: Request, call_next):
        request.state.data_path = data_path
        return await call_next(request)

    @app.get("/api/rxsafety/drug/{name}")
    def drug_card(name: str, live: bool = Query(default=False)) -> JSONResponse:
        try:
            card = get_engine(live=live, data_path=data_path).card(name)
        except (SourceError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(card.to_dict())

    @app.post("/api/rxsafety/triage")
    def triage(body: TriageBody) -> JSONResponse:
        eng = get_engine(live=body.live, data_path=data_path)
        try:
            report = eng.triage(
                drug=body.drug,
                drugs=body.drugs,
                prescription=body.prescription,
                patient_meds=body.patient_meds,
            )
        except (SourceError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(report.to_dict())

    @app.get("/api/rxsafety/health")
    def health() -> JSONResponse:
        return JSONResponse(get_engine(live=False, data_path=data_path).health())

    @app.post("/api/rxsafety/demo/heal")
    def heal_demo(stream: bool = Query(default=False)) -> Any:
        result = get_engine(live=False, data_path=data_path).heal_demo()
        if not stream:
            return JSONResponse(result)

        def events() -> Iterator[bytes]:
            yield _sse("disclaimer", {"text": DISCLAIMER})
            for step in result.get("steps") or []:
                yield _sse(step.get("stage") or "step", step)
            yield _sse("done", {"healed": result.get("healed"), "escalated": result.get("escalated")})

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/api/rxsafety/samples")
    def samples() -> JSONResponse:
        return JSONResponse({"drugs": list(SAMPLE_DRUGS), "disclaimer": DISCLAIMER})

    if WEB_DIR.is_dir():
        index = WEB_DIR / "index.html"

        @app.get("/")
        def index_page() -> FileResponse:
            if not index.is_file():
                raise HTTPException(status_code=404, detail="web console missing")
            return FileResponse(index)

        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    return app


def _sse(event: str, data: dict[str, Any]) -> bytes:
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


app = create_app()
