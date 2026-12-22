"""Developer dashboard for the LSK ML platform."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from lsk_common.db import Dataset, Deployment, Experiment, ModelVersion, TrainingJob, get_engine, session_scope
from lsk_common.observability import instrument_request, metrics_response, setup_tracing

STATIC = Path(__file__).resolve().parents[1] / "static"
app = FastAPI(title="LSK ML Portal", version="0.1.0")
setup_tracing(app, "lsk-ml-portal")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.middleware("http")
async def metrics_middleware(request, call_next):  # type: ignore[no-untyped-def]
    return await instrument_request("ml-portal", request, call_next)


@app.on_event("startup")
def _startup() -> None:
    get_engine()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "ml-portal"}


@app.get("/metrics")
def metrics():
    return metrics_response()


@app.get("/api/summary")
def summary() -> dict:
    with session_scope() as session:
        return {
            "datasets": [ {"id": d.id, "name": d.name, "version": d.version} for d in session.query(Dataset).all() ],
            "experiments": [ {"id": e.id, "name": e.name} for e in session.query(Experiment).all() ],
            "jobs": [
                {"id": j.id, "state": j.state, "model_version_id": j.model_version_id}
                for j in session.query(TrainingJob).all()
            ],
            "models": [
                {"id": m.id, "name": m.name, "version": m.version, "stage": m.stage}
                for m in session.query(ModelVersion).all()
            ],
            "deployments": [
                {"id": d.id, "name": d.name, "state": d.state, "environment": d.environment}
                for d in session.query(Deployment).all()
            ],
        }
