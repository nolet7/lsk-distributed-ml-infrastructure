"""Prove automatic rollback when a degraded canary exceeds latency thresholds."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from lsk_common.security import write_checksums


def _auth(client, username, password):
    token = client.post("/v1/auth/token", json={"username": username, "password": password}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def test_degraded_canary_auto_rollback(data_dir, monkeypatch):
    monkeypatch.setenv("CANARY_MIN_REQUESTS", "6")
    monkeypatch.setenv("CANARY_LATENCY_P95_MS", "200")
    monkeypatch.setenv("CANARY_ERROR_RATE_THRESHOLD", "0.9")
    monkeypatch.setenv("JOB_CONTROLLER_URL", "http://job-controller.invalid")
    from lsk_common.config import reset_settings_cache
    from lsk_common.db import reset_engine

    reset_settings_cache()
    reset_engine()

    from control_plane.app import app as control_app
    from inference_gateway.app import app as infer_app
    from inference_gateway.runtime import clear_cache, predict_tabular
    from job_controller.runner import execute_job

    from lsk_common.db import Deployment, ModelVersion, session_scope
    from lsk_common.states import DeploymentState

    control = TestClient(control_app)
    _ = infer_app
    dev = _auth(control, "developer", "developer-local")
    approver = _auth(control, "approver", "approver-local")

    dataset = control.post(
        "/v1/datasets",
        headers=dev,
        json={"name": "enterprise-risk", "version": "canary", "rows": 400, "seed": 9},
    ).json()
    experiment = control.post("/v1/experiments", headers=dev, json={"name": "canary-exp"}).json()
    job = control.post(
        "/v1/training/jobs",
        headers=dev,
        json={
            "experiment_id": experiment["id"],
            "dataset_id": dataset["id"],
            "entrypoint": "workloads.training.tabular_train",
            "hyperparameters": {"epochs": 4},
        },
    ).json()
    execute_job(job["id"])
    job = control.get(f"/v1/training/jobs/{job['id']}", headers=dev).json()
    assert job["state"] == "successful"
    stable_id = job["model_version_id"]
    evaluation = control.post(
        "/v1/evaluations",
        headers=dev,
        json={"model_version_id": stable_id, "dataset_id": dataset["id"]},
    ).json()
    assert evaluation.get("passed") is True, evaluation
    promotion = control.post(
        "/v1/promotions",
        headers=dev,
        json={"model_version_id": stable_id, "to_stage": "approved"},
    ).json()
    assert "id" in promotion, promotion
    control.post(
        f"/v1/promotions/{promotion['id']}/decide",
        headers=approver,
        json={"approve": True},
    )

    with session_scope() as session:
        stable = session.get(ModelVersion, stable_id)
        assert stable is not None
        degraded_dir = Path(data_dir) / "degraded-model"
        if degraded_dir.exists():
            shutil.rmtree(degraded_dir)
        shutil.copytree(stable.artifact_uri, degraded_dir)
        config = json.loads((degraded_dir / "config.json").read_text(encoding="utf-8"))
        config["degraded"] = True
        (degraded_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        write_checksums(degraded_dir)
        degraded_id = "mv_degraded_canary"
        session.add(
            ModelVersion(
                id=degraded_id,
                name=stable.name,
                version=stable.version + 1,
                stage=stable.stage,
                artifact_uri=str(degraded_dir),
                checksum="degraded",
                dataset_id=stable.dataset_id,
                owner="developer",
                team="risk",
            )
        )

    # Deploy stable using inference app warmup through control plane requires gateway URL.
    # For this in-process test, create the deployment row and call the gateway directly.
    from inference_gateway.runtime import warmup

    from lsk_common.db import new_id

    warmup(stable_id)
    warmup(degraded_id)
    clear_cache()
    dep_id = new_id("dep")
    with session_scope() as session:
        session.add(
            Deployment(
                id=dep_id,
                name="canary-demo",
                model_version_id=stable_id,
                previous_model_version_id=stable_id,
                candidate_model_version_id=degraded_id,
                environment="staging",
                state=DeploymentState.SUCCESSFUL.value,
                strategy="canary",
                canary_percent=100,
                engine="cpu-fallback",
                owner="developer",
                team="risk",
            )
        )

    features = {
        "tenure_months": 10,
        "monthly_spend": 130.0,
        "support_tickets": 1,
        "late_payments": 0,
        "product_count": 2,
        "engagement_score": 0.4,
        "region_risk": 0.3,
        "contract_value": 2100.0,
    }
    for _ in range(8):
        predict_tabular(dep_id, features, timeout_seconds=5)

    with session_scope() as session:
        deployment = session.get(Deployment, dep_id)
        assert deployment is not None
        assert deployment.state == DeploymentState.ROLLED_BACK.value
        assert deployment.candidate_model_version_id == ""
        assert deployment.model_version_id == stable_id
