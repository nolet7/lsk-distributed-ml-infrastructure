"""Model monitoring API."""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lsk_common.db import (
    Dataset,
    Deployment,
    InferenceLog,
    ModelVersion,
    MonitorAlert,
    audit,
    get_engine,
    new_id,
    session_scope,
    to_dict,
)
from lsk_common.observability import DRIFT, instrument_request, metrics_response, setup_tracing
from model_monitor.drift import ks_statistic, missing_rate, psi

app = FastAPI(title="LSK Model Monitor", version="0.1.0")
setup_tracing(app, "lsk-model-monitor")

FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_spend",
    "support_tickets",
    "late_payments",
    "product_count",
    "engagement_score",
    "region_risk",
    "contract_value",
]


@app.middleware("http")
async def metrics_middleware(request, call_next):  # type: ignore[no-untyped-def]
    return await instrument_request("model-monitor", request, call_next)


@app.on_event("startup")
def _startup() -> None:
    get_engine()


class Thresholds(BaseModel):
    psi: float = 0.2
    ks: float = 0.2
    missing_rate: float = 0.05
    error_rate: float = 0.1


class AnalyzeRequest(BaseModel):
    deployment_id: str
    thresholds: Thresholds = Field(default_factory=Thresholds)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "model-monitor"}


@app.get("/readyz")
def readyz() -> dict:
    return {"status": "ready"}


@app.get("/metrics")
def metrics():
    return metrics_response()


@app.post("/v1/monitor/analyze")
def analyze(body: AnalyzeRequest) -> dict:
    with session_scope() as session:
        deployment = session.get(Deployment, body.deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="deployment not found")
        logs = (
            session.query(InferenceLog)
            .filter(InferenceLog.deployment_id == body.deployment_id)
            .all()
        )
        mv = session.get(ModelVersion, deployment.model_version_id)
        dataset = session.get(Dataset, mv.dataset_id) if mv and mv.dataset_id else None
        feature_rows = [json.loads(log.features_json or "{}") for log in logs]
        predictions = [json.loads(log.prediction_json or "{}") for log in logs]
        error_rate = (
            sum(1 for log in logs if log.status != "ok") / max(len(logs), 1) if logs else 0.0
        )
        latencies = [log.latency_ms for log in logs]
        baseline: dict[str, list[float]] = {f: [] for f in FEATURE_COLUMNS}
        if dataset is not None:
            from pathlib import Path

            import pandas as pd

            csv_path = Path(dataset.uri) / "data.csv"
            if csv_path.exists():
                frame = pd.read_csv(csv_path)
                for feature in FEATURE_COLUMNS:
                    baseline[feature] = frame[feature].astype(float).tolist()

        report = {
            "deployment_id": body.deployment_id,
            "n_requests": len(logs),
            "error_rate": error_rate,
            "latency_p95_ms": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
            "missing_rate": missing_rate(feature_rows, FEATURE_COLUMNS),
            "prediction_mean": float(
                sum(p.get("probability", 0.0) for p in predictions) / max(len(predictions), 1)
            )
            if predictions
            else 0.0,
            "features": {},
            "alerts": [],
            "auto_retrain": False,
            "auto_promote": False,
            "note": "Drift alerts require evaluation and approval; the monitor never retrains or promotes automatically.",
        }
        for feature in FEATURE_COLUMNS:
            actual = [float(row[feature]) for row in feature_rows if feature in row]
            expected = baseline.get(feature) or actual
            feature_psi = psi(expected, actual) if actual else 0.0
            feature_ks = ks_statistic(expected, actual) if actual else 0.0
            DRIFT.labels(deployment=body.deployment_id, feature=feature).set(feature_psi)
            report["features"][feature] = {"psi": feature_psi, "ks": feature_ks}
            if feature_psi > body.thresholds.psi:
                alert = MonitorAlert(
                    id=new_id("alrt"),
                    deployment_id=body.deployment_id,
                    kind="data_drift",
                    severity="warning",
                    message=f"PSI drift on {feature}",
                    metric_value=feature_psi,
                    threshold=body.thresholds.psi,
                )
                session.add(alert)
                report["alerts"].append(to_dict(alert))
        if report["missing_rate"] > body.thresholds.missing_rate:
            alert = MonitorAlert(
                id=new_id("alrt"),
                deployment_id=body.deployment_id,
                kind="missing_features",
                severity="warning",
                message="Missing feature rate exceeded threshold",
                metric_value=report["missing_rate"],
                threshold=body.thresholds.missing_rate,
            )
            session.add(alert)
            report["alerts"].append(to_dict(alert))
        if error_rate > body.thresholds.error_rate:
            alert = MonitorAlert(
                id=new_id("alrt"),
                deployment_id=body.deployment_id,
                kind="inference_errors",
                severity="critical",
                message="Inference error rate exceeded threshold",
                metric_value=error_rate,
                threshold=body.thresholds.error_rate,
            )
            session.add(alert)
            report["alerts"].append(to_dict(alert))
        audit(session, "monitor", "monitor.analyze", "deployment", body.deployment_id, {"alerts": len(report["alerts"])})
        return report


@app.get("/v1/monitor/alerts")
def list_alerts() -> dict:
    with session_scope() as session:
        rows = session.query(MonitorAlert).order_by(MonitorAlert.created_at.desc()).limit(100).all()
        return {"items": [to_dict(r) for r in rows]}
