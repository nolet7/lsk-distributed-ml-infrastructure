from fastapi.testclient import TestClient


def test_control_plane_auth_and_rbac(data_dir):
    from control_plane.app import app

    client = TestClient(app)
    assert client.get("/healthz").json()["status"] == "ok"
    denied = client.post("/v1/datasets", json={"name": "enterprise-risk"})
    assert denied.status_code == 401

    token = client.post("/v1/auth/token", json={"username": "viewer", "password": "viewer-local"}).json()
    viewer = {"Authorization": f"Bearer {token['access_token']}"}
    forbidden = client.post("/v1/datasets", json={"name": "enterprise-risk"}, headers=viewer)
    assert forbidden.status_code == 403

    bad = client.post("/v1/auth/token", json={"username": "developer", "password": "wrong"})
    assert bad.status_code == 401


def test_inference_openai_contract(data_dir):
    from inference_gateway.app import app

    from lsk_common.auth import Principal, issue_token
    from lsk_common.states import Role

    client = TestClient(app)
    token = issue_token(Principal("developer", Role.DEVELOPER, "risk"))["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    models = client.get("/v1/models", headers=headers)
    assert models.status_code == 200
    ids = [m["id"] for m in models.json()["data"]]
    assert "cpu-mock-llm" in ids
    chat = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "cpu-mock-llm", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 4},
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["engine"] == "cpu-mock-llm"
    assert "choices" in body
