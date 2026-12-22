"""Job controller HTTP API."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from job_controller.runner import JobWorker, execute_job
from lsk_common.config import get_settings
from lsk_common.db import TrainingJob, get_engine, session_scope, to_dict
from lsk_common.observability import instrument_request, metrics_response, setup_tracing
from lsk_common.states import JobState

worker = JobWorker()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    if not get_settings().sync_jobs:
        worker.start()
    yield
    worker.stop()


app = FastAPI(title="LSK Job Controller", version="0.1.0", lifespan=lifespan)
setup_tracing(app, "lsk-job-controller")


@app.middleware("http")
async def metrics_middleware(request, call_next):  # type: ignore[no-untyped-def]
    return await instrument_request("job-controller", request, call_next)


class EnqueueRequest(BaseModel):
    job_id: str = Field(min_length=3)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "job-controller"}


@app.get("/readyz")
def readyz() -> dict:
    get_engine()
    return {"status": "ready", "service": "job-controller"}


@app.get("/metrics")
def metrics():
    return metrics_response()


@app.post("/internal/jobs/run")
def run_job(body: EnqueueRequest) -> dict:
    with session_scope() as session:
        job = session.get(TrainingJob, body.job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job.state not in {JobState.PENDING.value, JobState.RUNNING.value}:
            return to_dict(job)
    if get_settings().sync_jobs:
        execute_job(body.job_id)
    with session_scope() as session:
        job = session.get(TrainingJob, body.job_id)
        assert job is not None
        return to_dict(job)


@app.get("/internal/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    with session_scope() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        payload = to_dict(job)
        payload["spec"] = json.loads(job.spec_json)
        return payload


@app.post("/internal/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    settings = get_settings()
    with session_scope() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job.state in {
            JobState.SUCCESSFUL.value,
            JobState.FAILED.value,
            JobState.CANCELLED.value,
            JobState.TIMED_OUT.value,
        }:
            return to_dict(job)
        job.cancel_requested = True
        if job.state == JobState.PENDING.value:
            job.state = JobState.CANCELLED.value
        payload = to_dict(job)
    flag = settings.data_dir() / "cancel" / f"{job_id}.flag"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("cancel\n", encoding="utf-8")
    return payload
