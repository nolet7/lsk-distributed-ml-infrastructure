#!/usr/bin/env python3
"""Full CPU-only workflow: data -> train -> register -> evaluate -> approve -> deploy -> infer -> monitor -> rollback."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python" / "src"))

from lsk_sdk import LskClient  # noqa: E402

CONTROL = os.environ.get("CONTROL_PLANE_URL", "http://127.0.0.1:8080")
INFER = os.environ.get("INFERENCE_GATEWAY_URL", "http://127.0.0.1:8082")
MONITOR = os.environ.get("MODEL_MONITOR_URL", "http://127.0.0.1:8083")
FINOPS = os.environ.get("FINOPS_URL", "http://127.0.0.1:8084")
OUT = Path(os.environ.get("E2E_OUTPUT", ROOT / "docs" / "e2e-cpu-results.json"))


def wait_stack() -> None:
    for _ in range(60):
        try:
            if httpx.get(f"{CONTROL}/readyz", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError("control plane not ready")


def main() -> None:
    wait_stack()
    evidence: dict = {"profile": "local-cpu", "gpu": False, "steps": []}
    developer = LskClient(CONTROL, INFER)
    developer.login("developer", "developer-local")
    approver = LskClient(CONTROL, INFER)
    approver.login("approver", "approver-local")

    dataset = developer.register_dataset("enterprise-risk", version="e2e", rows=1600, seed=11)
    evidence["steps"].append({"register_dataset": dataset["id"], "checksum": dataset["checksum"]})

    experiment = developer.create_experiment("e2e-cpu", "CPU-only end-to-end workflow")
    evidence["steps"].append({"create_experiment": experiment["id"]})

    job = developer.submit_training_job(
        experiment_id=experiment["id"],
        dataset_id=dataset["id"],
        hyperparameters={"epochs": 8, "batch_size": 64},
        entrypoint="workloads.training.ray_tabular_train",
        timeout_seconds=300,
    )
    job = developer.wait_for_job(job["id"], timeout_seconds=300)
    evidence["steps"].append(
        {
            "training_job": job["id"],
            "state": job["state"],
            "metrics": job.get("metrics") or json.loads(job.get("metrics_json") or "{}"),
            "mlflow_run_id": job.get("mlflow_run_id"),
            "model_version_id": job.get("model_version_id"),
        }
    )
    if job["state"] != "successful":
        raise SystemExit(f"training failed: {job}")

    model_id = job["model_version_id"]
    registered = developer.register_model(model_id)
    evidence["steps"].append({"register_model": registered["id"], "stage": registered["stage"]})

    evaluation = developer.evaluate_model(model_id, dataset["id"])
    evidence["steps"].append(
        {
            "evaluate": evaluation["id"],
            "passed": evaluation["passed"],
            "metrics": evaluation.get("metrics") or json.loads(evaluation.get("metrics_json") or "{}"),
        }
    )
    if not evaluation["passed"]:
        raise SystemExit(f"evaluation gate failed: {evaluation}")

    promotion = developer.request_promotion(model_id, "approved", "e2e promotion")
    decided = approver.decide_promotion(promotion["id"], True, "meets evaluation gates")
    evidence["steps"].append({"promotion": decided["id"], "status": decided["status"], "stage": decided.get("model_stage")})

    deployment = developer.deploy_model(
        name="enterprise-risk-staging",
        model_version_id=model_id,
        environment="staging",
    )
    evidence["steps"].append({"deploy": deployment["id"], "state": deployment["state"]})

    features = {
        "tenure_months": 12,
        "monthly_spend": 140.0,
        "support_tickets": 2,
        "late_payments": 1,
        "product_count": 2,
        "engagement_score": 0.35,
        "region_risk": 0.6,
        "contract_value": 2200.0,
    }
    prediction = developer.predict(deployment["id"], features)
    evidence["steps"].append({"predict": prediction})

    chat = developer.chat("Summarize the local CPU inference profile.")
    evidence["steps"].append(
        {
            "chat_engine": chat.get("engine"),
            "disclaimer": chat.get("disclaimer"),
            "completion_tokens": chat.get("usage", {}).get("completion_tokens"),
        }
    )

    for _ in range(8):
        developer.predict(deployment["id"], features)

    monitor = httpx.post(
        f"{MONITOR}/v1/monitor/analyze",
        json={"deployment_id": deployment["id"]},
        timeout=30,
    )
    monitor.raise_for_status()
    monitor_payload = monitor.json()
    evidence["steps"].append(
        {
            "monitor_requests": monitor_payload["n_requests"],
            "auto_retrain": monitor_payload["auto_retrain"],
            "alerts": len(monitor_payload["alerts"]),
        }
    )

    rolled = developer.rollback(deployment["id"])
    evidence["steps"].append({"rollback": rolled["id"], "state": rolled["state"]})

    httpx.post(f"{FINOPS}/v1/finops/refresh", params={"cloud": "local"}, timeout=30).raise_for_status()
    finops = httpx.get(f"{FINOPS}/v1/finops/summary", timeout=30).json()
    evidence["steps"].append(
        {
            "finops_billed": finops["billed"],
            "disclaimer": finops["disclaimer"],
            "teams": list(finops["by_team"].keys()),
        }
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    developer.close()
    approver.close()


if __name__ == "__main__":
    main()
