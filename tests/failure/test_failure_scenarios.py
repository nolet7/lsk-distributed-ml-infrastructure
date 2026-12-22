"""Safe local failure scenarios. These simulate faults; they are not hardware GPU failures."""

from pathlib import Path

from fastapi.testclient import TestClient

from lsk_common.security import write_checksums


def _auth(client, username, password):
    token = client.post("/v1/auth/token", json={"username": username, "password": password}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def test_invalid_model_deployment_and_missing_artifact(data_dir):
    from control_plane.app import app

    client = TestClient(app)
    dev = _auth(client, "developer", "developer-local")
    missing = client.post(
        "/v1/deployments",
        headers=dev,
        json={"name": "nope", "model_version_id": "mv_does_not_exist", "environment": "staging"},
    )
    assert missing.status_code == 404


def test_readiness_failure_on_corrupt_artifact(data_dir, tmp_path):
    from inference_gateway.app import app as infer_app
    from inference_gateway.runtime import warmup

    from lsk_common.db import ModelVersion, get_engine, session_scope
    from lsk_common.states import PromotionStage

    get_engine()
    model_dir = Path(data_dir) / "corrupt-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    write_checksums(model_dir)
    with session_scope() as session:
        session.add(
            ModelVersion(
                id="mv_corrupt",
                name="corrupt",
                version=1,
                stage=PromotionStage.APPROVED.value,
                artifact_uri=str(model_dir),
                checksum="00",
                owner="developer",
                team="risk",
            )
        )
    try:
        warmup("mv_corrupt")
        raise AssertionError("expected warmup failure")
    except AssertionError:
        raise
    except Exception:
        pass
    client = TestClient(infer_app)
    response = client.post("/internal/warmup/mv_corrupt")
    assert response.status_code == 400


def test_cancel_pending_job(data_dir):
    from control_plane.app import app

    from lsk_common.db import TrainingJob, new_id, session_scope
    from lsk_common.states import JobState

    client = TestClient(app)
    dev = _auth(client, "developer", "developer-local")
    # create a pending job directly
    job_id = new_id("job")
    with session_scope() as session:
        session.add(
            TrainingJob(
                id=job_id,
                experiment_id="exp_x",
                state=JobState.PENDING.value,
                spec_json="{}",
                owner="developer",
                team="risk",
            )
        )
    cancelled = client.post(f"/v1/training/jobs/{job_id}/cancel", headers=dev)
    assert cancelled.status_code == 200
    assert cancelled.json()["state"] in {"cancelled", "pending"}


def test_checksum_mismatch(data_dir):
    from lsk_common.security import PolicyError, verify_checksums

    path = Path(data_dir) / "art"
    path.mkdir()
    (path / "config.json").write_text("{}", encoding="utf-8")
    write_checksums(path)
    (path / "config.json").write_text('{"tampered": true}', encoding="utf-8")
    try:
        verify_checksums(path)
        raise AssertionError("expected checksum mismatch")
    except PolicyError:
        pass
