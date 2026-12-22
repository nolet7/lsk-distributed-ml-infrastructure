"""Synchronous SDK wrapping the authenticated control-plane REST API."""

from __future__ import annotations

from typing import Any

import httpx


class LskClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        inference_url: str = "http://127.0.0.1:8082",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.inference_url = inference_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout)
        self._token: str | None = None

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "LskClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        if not self._token:
            raise RuntimeError("not authenticated; call login() first")
        return {"Authorization": f"Bearer {self._token}"}

    def login(self, username: str, password: str) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/auth/token",
            json={"username": username, "password": password},
        )
        response.raise_for_status()
        payload = response.json()
        self._token = payload["access_token"]
        return payload

    def register_dataset(self, name: str, version: str = "v1", **kwargs: Any) -> dict[str, Any]:
        body = {"name": name, "version": version, **kwargs}
        response = self._client.post(f"{self.base_url}/v1/datasets", json=body, headers=self._headers())
        response.raise_for_status()
        return response.json()

    def create_experiment(self, name: str, description: str = "") -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/experiments",
            json={"name": name, "description": description},
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def submit_training_job(self, **kwargs: Any) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/training/jobs",
            json=kwargs,
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def get_training_job(self, job_id: str) -> dict[str, Any]:
        response = self._client.get(
            f"{self.base_url}/v1/training/jobs/{job_id}",
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def wait_for_job(self, job_id: str, timeout_seconds: float = 180.0, poll: float = 0.5) -> dict[str, Any]:
        import time

        deadline = time.time() + timeout_seconds
        terminal = {"successful", "failed", "cancelled", "timed_out"}
        while time.time() < deadline:
            job = self.get_training_job(job_id)
            if job["state"] in terminal:
                return job
            time.sleep(poll)
        raise TimeoutError(f"job {job_id} did not finish in {timeout_seconds}s")

    def cancel_training_job(self, job_id: str) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/training/jobs/{job_id}/cancel",
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def list_models(self) -> dict[str, Any]:
        response = self._client.get(f"{self.base_url}/v1/models", headers=self._headers())
        response.raise_for_status()
        return response.json()

    def register_model(self, model_version_id: str) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/models/{model_version_id}/register",
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def evaluate_model(self, model_version_id: str, dataset_id: str | None = None) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/evaluations",
            json={"model_version_id": model_version_id, "dataset_id": dataset_id},
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def request_promotion(self, model_version_id: str, to_stage: str = "approved", reason: str = "") -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/promotions",
            json={"model_version_id": model_version_id, "to_stage": to_stage, "reason": reason},
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def decide_promotion(self, promotion_id: str, approve: bool, reason: str = "") -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/promotions/{promotion_id}/decide",
            json={"approve": approve, "reason": reason},
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def deploy_model(self, **kwargs: Any) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/deployments",
            json=kwargs,
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def get_deployment(self, deployment_id: str) -> dict[str, Any]:
        response = self._client.get(
            f"{self.base_url}/v1/deployments/{deployment_id}",
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def predict(self, deployment_id: str, features: dict[str, float]) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/predict",
            json={"deployment_id": deployment_id, "features": features},
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def rollback(self, deployment_id: str) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}/v1/deployments/{deployment_id}/rollback",
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()

    def chat(self, prompt: str, max_tokens: int = 16) -> dict[str, Any]:
        response = self._client.post(
            f"{self.inference_url}/v1/chat/completions",
            json={
                "model": "cpu-mock-llm",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
            },
            headers=self._headers(),
        )
        response.raise_for_status()
        return response.json()
