
from fastapi.testclient import TestClient


def _auth(client: TestClient, username: str, password: str) -> dict:
    token = client.post("/v1/auth/token", json={"username": username, "password": password}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def test_training_eval_promotion_gates(data_dir, monkeypatch):
    monkeypatch.setenv("JOB_CONTROLLER_URL", "http://job-controller.invalid")
    from lsk_common.config import reset_settings_cache

    reset_settings_cache()
    from control_plane.app import app
    from job_controller.runner import execute_job


    client = TestClient(app)
    dev = _auth(client, "developer", "developer-local")
    approver = _auth(client, "approver", "approver-local")

    dataset = client.post(
        "/v1/datasets",
        headers=dev,
        json={"name": "enterprise-risk", "version": "it1", "rows": 500, "seed": 4},
    ).json()
    experiment = client.post(
        "/v1/experiments",
        headers=dev,
        json={"name": "integration-exp"},
    ).json()
    job = client.post(
        "/v1/training/jobs",
        headers=dev,
        json={
            "experiment_id": experiment["id"],
            "dataset_id": dataset["id"],
            "entrypoint": "workloads.training.tabular_train",
            "hyperparameters": {"epochs": 5},
        },
    ).json()
    execute_job(job["id"])
    job = client.get(f"/v1/training/jobs/{job['id']}", headers=dev).json()
    assert job["state"] == "successful"
    model_id = job["model_version_id"]

    blocked = client.post(
        "/v1/promotions",
        headers=dev,
        json={"model_version_id": model_id, "to_stage": "approved"},
    )
    # registered but not evaluated yet
    assert blocked.status_code == 409

    evaluation = client.post(
        "/v1/evaluations",
        headers=dev,
        json={"model_version_id": model_id, "dataset_id": dataset["id"]},
    ).json()
    assert evaluation["passed"] is True

    promotion = client.post(
        "/v1/promotions",
        headers=dev,
        json={"model_version_id": model_id, "to_stage": "approved"},
    ).json()
    decided = client.post(
        f"/v1/promotions/{promotion['id']}/decide",
        headers=approver,
        json={"approve": True, "reason": "ok"},
    ).json()
    assert decided["status"] == "approved"

    # developer cannot approve
    promotion2 = client.post(
        "/v1/promotions",
        headers=dev,
        json={"model_version_id": model_id, "to_stage": "staging"},
    ).json()
    denied = client.post(
        f"/v1/promotions/{promotion2['id']}/decide",
        headers=dev,
        json={"approve": True},
    )
    assert denied.status_code == 403
