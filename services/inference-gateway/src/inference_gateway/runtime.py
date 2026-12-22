"""Model loading, routing, canary selection, and automatic rollback."""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from pathlib import Path

from lsk_common.config import get_settings
from lsk_common.db import Deployment, InferenceLog, ModelVersion, audit, new_id, session_scope, utcnow
from lsk_common.observability import INFERENCE, INFERENCE_LATENCY
from lsk_common.security import verify_checksums
from lsk_common.states import DeploymentState

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workloads.inference.mock_llm import MockLLM  # noqa: E402
from workloads.inference.tabular_engine import TabularEngine  # noqa: E402

_LOCK = threading.Lock()
_TABULAR: dict[str, TabularEngine] = {}
_LLM = MockLLM()
_LATENCIES: dict[str, list[float]] = {}
_INFLIGHT = 0


def inflight() -> int:
    return _INFLIGHT


def load_tabular(model_version_id: str) -> TabularEngine:
    with _LOCK:
        if model_version_id in _TABULAR:
            return _TABULAR[model_version_id]
    with session_scope() as session:
        mv = session.get(ModelVersion, model_version_id)
        if mv is None:
            raise FileNotFoundError(f"unknown model version {model_version_id}")
        artifact = Path(mv.artifact_uri)
    if not artifact.exists():
        raise FileNotFoundError(f"artifact unavailable: {artifact}")
    verify_checksums(artifact)
    engine = TabularEngine(artifact)
    with _LOCK:
        _TABULAR[model_version_id] = engine
    return engine


def warmup(model_version_id: str) -> None:
    engine = load_tabular(model_version_id)
    engine.predict_row([12, 100, 1, 0, 2, 0.5, 0.2, 2000])


def choose_model(deployment: Deployment) -> tuple[str, str]:
    if deployment.candidate_model_version_id and deployment.canary_percent > 0:
        if random.randint(1, 100) <= deployment.canary_percent:
            return deployment.candidate_model_version_id, "canary"
    return deployment.model_version_id, "stable"


def record_and_maybe_rollback(
    deployment_id: str,
    model_version_id: str,
    latency_ms: float,
    status: str,
    prediction: dict,
    features: dict,
    tokens_out: int = 0,
) -> None:
    settings = get_settings()
    with session_scope() as session:
        deployment = session.get(Deployment, deployment_id)
        if deployment is None:
            return
        deployment.request_count += 1
        if status != "ok":
            deployment.error_count += 1
        deployment.latency_ms_sum += latency_ms
        deployment.updated_at = utcnow()
        session.add(
            InferenceLog(
                id=new_id("inf"),
                deployment_id=deployment_id,
                model_version_id=model_version_id,
                latency_ms=latency_ms,
                status=status,
                tokens_out=tokens_out,
                prediction_json=json.dumps(prediction),
                features_json=json.dumps(features),
            )
        )
        latencies = _LATENCIES.setdefault(deployment_id, [])
        latencies.append(latency_ms)
        if len(latencies) > 500:
            del latencies[: len(latencies) - 500]

        if (
            deployment.candidate_model_version_id
            and deployment.request_count >= settings.canary_min_requests
        ):
            error_rate = deployment.error_count / max(deployment.request_count, 1)
            ordered = sorted(latencies)
            p95 = ordered[int(0.95 * (len(ordered) - 1))] if ordered else 0.0
            if error_rate > settings.canary_error_rate_threshold or p95 > settings.canary_latency_p95_ms:
                previous = deployment.previous_model_version_id or deployment.model_version_id
                deployment.candidate_model_version_id = ""
                deployment.canary_percent = 0
                deployment.model_version_id = previous
                deployment.state = DeploymentState.ROLLED_BACK.value
                audit(
                    session,
                    "system",
                    "deployment.auto_rollback",
                    "deployment",
                    deployment_id,
                    {"error_rate": error_rate, "p95_ms": p95, "restored": previous},
                )


def predict_tabular(deployment_id: str, features: dict, timeout_seconds: float) -> dict:
    global _INFLIGHT
    settings = get_settings()
    if _INFLIGHT >= settings.inference_max_concurrency:
        raise RuntimeError("backpressure: concurrency limit reached")
    _INFLIGHT += 1
    started = time.perf_counter()
    status = "ok"
    prediction: dict = {}
    model_version_id = ""
    try:
        with session_scope() as session:
            deployment = session.get(Deployment, deployment_id)
            if deployment is None:
                raise FileNotFoundError("deployment not found")
            if deployment.state not in {
                DeploymentState.SUCCESSFUL.value,
                DeploymentState.RUNNING.value,
                DeploymentState.DEGRADED.value,
                DeploymentState.ROLLED_BACK.value,
            }:
                raise RuntimeError(f"deployment not ready: {deployment.state}")
            model_version_id, route = choose_model(deployment)
        engine = load_tabular(model_version_id)
        prediction = engine.predict_features(features)
        prediction["route"] = route
        prediction["model_version_id"] = model_version_id
        prediction["deployment_id"] = deployment_id
        elapsed = time.perf_counter() - started
        if elapsed > timeout_seconds:
            status = "timeout"
            raise TimeoutError("inference timeout")
        return prediction
    except Exception:
        status = "error"
        raise
    finally:
        latency_ms = (time.perf_counter() - started) * 1000
        INFERENCE.labels(deployment=deployment_id, status=status).inc()
        INFERENCE_LATENCY.labels(deployment=deployment_id).observe(latency_ms / 1000)
        if model_version_id:
            record_and_maybe_rollback(
                deployment_id, model_version_id, latency_ms, status, prediction, features
            )
        _INFLIGHT -= 1


def generate_llm(prompt: str, max_tokens: int) -> dict:
    return _LLM.generate(prompt, max_tokens=max_tokens)


def stream_llm(prompt: str, max_tokens: int):
    return _LLM.stream(prompt, max_tokens=max_tokens)


def clear_cache() -> None:
    with _LOCK:
        _TABULAR.clear()
