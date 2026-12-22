from fastapi.testclient import TestClient


def _auth(client: TestClient, username: str, password: str) -> dict:
    token = client.post("/v1/auth/token", json={"username": username, "password": password}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def test_duplicate_dataset_version_is_rejected(data_dir):
    from control_plane.app import app

    client = TestClient(app)
    dev = _auth(client, "developer", "developer-local")
    first = client.post(
        "/v1/datasets",
        headers=dev,
        json={"name": "enterprise-risk", "version": "dup1", "rows": 200, "seed": 1},
    )
    assert first.status_code == 200
    second = client.post(
        "/v1/datasets",
        headers=dev,
        json={"name": "enterprise-risk", "version": "dup1", "rows": 200, "seed": 99},
    )
    assert second.status_code == 409


def test_evaluated_model_cannot_skip_approval(data_dir, monkeypatch):
    monkeypatch.setenv("JOB_CONTROLLER_URL", "http://job-controller.invalid")
    from lsk_common.config import reset_settings_cache

    reset_settings_cache()
    from control_plane.app import app
    from job_controller.runner import execute_job

    client = TestClient(app)
    dev = _auth(client, "developer", "developer-local")
    dataset = client.post(
        "/v1/datasets",
        headers=dev,
        json={"name": "enterprise-risk", "version": "gate1", "rows": 400, "seed": 3},
    ).json()
    experiment = client.post("/v1/experiments", headers=dev, json={"name": "gate-exp"}).json()
    job = client.post(
        "/v1/training/jobs",
        headers=dev,
        json={
            "experiment_id": experiment["id"],
            "dataset_id": dataset["id"],
            "entrypoint": "workloads.training.tabular_train",
            "hyperparameters": {"epochs": 4, "seed": 11},
        },
    ).json()
    execute_job(job["id"])
    job = client.get(f"/v1/training/jobs/{job['id']}", headers=dev).json()
    model_id = job["model_version_id"]
    evaluation = client.post(
        "/v1/evaluations",
        headers=dev,
        json={"model_version_id": model_id, "dataset_id": dataset["id"]},
    ).json()
    assert evaluation["passed"] is True
    denied = client.post(
        "/v1/deployments",
        headers=dev,
        json={"name": "too-early", "model_version_id": model_id, "environment": "staging"},
    )
    assert denied.status_code == 409
