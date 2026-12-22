"""Cost attribution using configurable cloud price inputs. Figures are estimates, not invoices."""

from __future__ import annotations

from datetime import datetime

from fastapi import FastAPI
from pydantic import BaseModel

from lsk_common.config import get_settings
from lsk_common.db import (
    Budget,
    Deployment,
    FinOpsRecord,
    InferenceLog,
    TrainingJob,
    get_engine,
    new_id,
    session_scope,
    to_dict,
)
from lsk_common.observability import instrument_request, metrics_response, setup_tracing
from lsk_common.states import JobState

app = FastAPI(title="LSK FinOps", version="0.1.0")
setup_tracing(app, "lsk-finops")


@app.middleware("http")
async def metrics_middleware(request, call_next):  # type: ignore[no-untyped-def]
    return await instrument_request("finops", request, call_next)


@app.on_event("startup")
def _startup() -> None:
    get_engine()
    with session_scope() as session:
        if session.get(Budget, "risk") is None:
            session.add(Budget(team="risk", monthly_usd=500.0, gpu_hour_quota=0.0, cpu_hour_quota=200.0))
        if session.get(Budget, "platform") is None:
            session.add(Budget(team="platform", monthly_usd=1000.0, gpu_hour_quota=40.0, cpu_hour_quota=500.0))


class PriceOverride(BaseModel):
    cloud: str = "gcp"
    cpu_hour: float | None = None
    gpu_hour: float | None = None


def _hours(job: TrainingJob) -> float:
    if not job.started_at or not job.finished_at:
        return 0.0
    start = job.started_at
    end = job.finished_at
    if isinstance(start, str):
        start = datetime.fromisoformat(start)
    if isinstance(end, str):
        end = datetime.fromisoformat(end)
    return max((end - start).total_seconds() / 3600.0, 0.0)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "finops"}


@app.get("/readyz")
def readyz() -> dict:
    return {"status": "ready"}


@app.get("/metrics")
def metrics():
    return metrics_response()


@app.post("/v1/finops/refresh")
def refresh(cloud: str = "local") -> dict:
    settings = get_settings()
    cpu_price = settings.price_gcp_cpu_hour if cloud == "gcp" else settings.price_aws_cpu_hour
    gpu_price = settings.price_gcp_gpu_t4_hour if cloud == "gcp" else settings.price_aws_gpu_t4_hour
    created = []
    with session_scope() as session:
        session.query(FinOpsRecord).delete()
        jobs = session.query(TrainingJob).all()
        for job in jobs:
            hours = _hours(job)
            spec = job.spec_json
            gpus = 0
            cpus = 1.0
            try:
                import json

                parsed = json.loads(spec)
                gpus = int((parsed.get("resources") or {}).get("gpus", 0))
                cpus = float((parsed.get("resources") or {}).get("cpu", 1))
            except Exception:
                pass
            cpu_hours = hours * cpus
            gpu_hours = hours * gpus
            cost = cpu_hours * cpu_price + gpu_hours * gpu_price
            record = FinOpsRecord(
                id=new_id("fin"),
                team=job.team,
                resource_type="training_job",
                resource_id=job.id,
                cpu_hours=cpu_hours,
                gpu_hours=gpu_hours,
                estimated_cost_usd=cost,
                cloud=cloud,
                billed=False,
            )
            session.add(record)
            created.append(record.id)
        deployments = session.query(Deployment).all()
        for dep in deployments:
            logs = session.query(InferenceLog).filter(InferenceLog.deployment_id == dep.id).all()
            tokens = sum(log.tokens_out for log in logs)
            record = FinOpsRecord(
                id=new_id("fin"),
                team=dep.team,
                resource_type="deployment",
                resource_id=dep.id,
                requests=len(logs),
                tokens=tokens,
                cpu_hours=0.0,
                gpu_hours=0.0,
                estimated_cost_usd=0.0 if cloud == "local" else (len(logs) * 0.00001),
                cloud=cloud,
                billed=False,
            )
            session.add(record)
            created.append(record.id)
    return {"records": len(created), "cloud": cloud, "billed": False, "note": "estimated costs only"}


@app.get("/v1/finops/summary")
def summary() -> dict:
    settings = get_settings()
    with session_scope() as session:
        records = session.query(FinOpsRecord).all()
        budgets = {b.team: to_dict(b) for b in session.query(Budget).all()}
        by_team: dict[str, dict] = {}
        for record in records:
            bucket = by_team.setdefault(
                record.team,
                {"cpu_hours": 0.0, "gpu_hours": 0.0, "estimated_cost_usd": 0.0, "requests": 0, "tokens": 0},
            )
            bucket["cpu_hours"] += record.cpu_hours
            bucket["gpu_hours"] += record.gpu_hours
            bucket["estimated_cost_usd"] += record.estimated_cost_usd
            bucket["requests"] += record.requests
            bucket["tokens"] += record.tokens
        underutilized = [
            to_dict(r)
            for r in records
            if r.resource_type == "training_job" and r.gpu_hours > 0 and r.cpu_hours == 0
        ]
        jobs = session.query(TrainingJob).filter(TrainingJob.state == JobState.SUCCESSFUL.value).count()
        return {
            "billed": False,
            "disclaimer": "All figures are estimated from configured price inputs, not cloud invoices.",
            "price_inputs": {
                "gcp_cpu_hour": settings.price_gcp_cpu_hour,
                "gcp_gpu_t4_hour": settings.price_gcp_gpu_t4_hour,
                "aws_cpu_hour": settings.price_aws_cpu_hour,
                "aws_gpu_t4_hour": settings.price_aws_gpu_t4_hour,
            },
            "by_team": by_team,
            "budgets": budgets,
            "successful_training_jobs": jobs,
            "underutilized_gpu_allocations": underutilized,
            "records": [to_dict(r) for r in records],
        }
