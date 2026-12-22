"""Prometheus metrics and optional OpenTelemetry helpers."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.requests import Request
from starlette.responses import Response

REQUESTS = Counter(
    "lsk_http_requests_total",
    "HTTP requests",
    ["service", "method", "path", "status"],
)
LATENCY = Histogram(
    "lsk_http_request_duration_seconds",
    "HTTP request latency",
    ["service", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
JOBS = Counter("lsk_training_jobs_total", "Training jobs by terminal state", ["state"])
INFERENCE = Counter("lsk_inference_requests_total", "Inference requests", ["deployment", "status"])
INFERENCE_LATENCY = Histogram(
    "lsk_inference_latency_seconds",
    "Inference latency",
    ["deployment"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
ACTIVE_JOBS = Gauge("lsk_training_jobs_active", "Currently running training jobs")
GPU_UTIL = Gauge("lsk_gpu_utilization_ratio", "GPU utilization (0 when no GPU is present)", ["node"])
DRIFT = Gauge("lsk_feature_psi", "Population stability index", ["deployment", "feature"])


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def instrument_request(service: str, request: Request, call_next):  # type: ignore[no-untyped-def]
    path = request.url.path
    with LATENCY.labels(service=service, path=path).time():
        response = await call_next(request)
    REQUESTS.labels(
        service=service,
        method=request.method,
        path=path,
        status=str(response.status_code),
    ).inc()
    return response


def setup_tracing(app, service_name: str) -> None:  # type: ignore[no-untyped-def]
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
        app.state.otel_service_name = service_name
    except Exception:
        # Tracing is best-effort in local CPU mode.
        app.state.otel_service_name = service_name
