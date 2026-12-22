"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    lsk_env: str = Field(default="local", alias="LSK_ENV")
    lsk_data_dir: str = Field(default="./.lsk-data", alias="LSK_DATA_DIR")
    lsk_database_url: str = Field(default="", alias="LSK_DATABASE_URL")
    lsk_jwt_secret: str = Field(
        default="change-me-local-dev-only-not-for-production",
        alias="LSK_JWT_SECRET",
    )
    lsk_jwt_issuer: str = Field(default="lsk-ml-platform", alias="LSK_JWT_ISSUER")
    lsk_jwt_audience: str = Field(default="lsk-ml-api", alias="LSK_JWT_AUDIENCE")
    lsk_token_ttl_seconds: int = Field(default=3600, alias="LSK_TOKEN_TTL_SECONDS")

    control_plane_url: str = Field(default="http://127.0.0.1:8080", alias="CONTROL_PLANE_URL")
    job_controller_url: str = Field(default="http://127.0.0.1:8081", alias="JOB_CONTROLLER_URL")
    inference_gateway_url: str = Field(
        default="http://127.0.0.1:8082", alias="INFERENCE_GATEWAY_URL"
    )
    model_monitor_url: str = Field(default="http://127.0.0.1:8083", alias="MODEL_MONITOR_URL")
    finops_url: str = Field(default="http://127.0.0.1:8084", alias="FINOPS_URL")

    mlflow_tracking_uri: str = Field(default="", alias="MLFLOW_TRACKING_URI")
    mlflow_artifact_root: str = Field(default="", alias="MLFLOW_ARTIFACT_ROOT")

    artifact_store: str = Field(default="file", alias="ARTIFACT_STORE")
    redis_url: str = Field(default="", alias="REDIS_URL")

    inference_engine: str = Field(default="cpu-fallback", alias="INFERENCE_ENGINE")
    inference_max_concurrency: int = Field(default=8, alias="INFERENCE_MAX_CONCURRENCY")
    inference_timeout_seconds: float = Field(default=30.0, alias="INFERENCE_TIMEOUT_SECONDS")
    inference_warmup: bool = Field(default=True, alias="INFERENCE_WARMUP")

    min_eval_accuracy: float = Field(default=0.55, alias="MIN_EVAL_ACCURACY")
    min_eval_f1: float = Field(default=0.50, alias="MIN_EVAL_F1")
    require_human_approval: bool = Field(default=True, alias="REQUIRE_HUMAN_APPROVAL")

    canary_error_rate_threshold: float = Field(
        default=0.15, alias="CANARY_ERROR_RATE_THRESHOLD"
    )
    canary_latency_p95_ms: float = Field(default=500.0, alias="CANARY_LATENCY_P95_MS")
    canary_min_requests: int = Field(default=20, alias="CANARY_MIN_REQUESTS")

    price_gcp_cpu_hour: float = Field(default=0.0316, alias="PRICE_GCP_CPU_HOUR")
    price_gcp_gpu_t4_hour: float = Field(default=0.35, alias="PRICE_GCP_GPU_T4_HOUR")
    price_gcp_gpu_l4_hour: float = Field(default=0.70, alias="PRICE_GCP_GPU_L4_HOUR")
    price_aws_cpu_hour: float = Field(default=0.0416, alias="PRICE_AWS_CPU_HOUR")
    price_aws_gpu_t4_hour: float = Field(default=0.526, alias="PRICE_AWS_GPU_T4_HOUR")
    price_aws_gpu_a10g_hour: float = Field(default=1.006, alias="PRICE_AWS_GPU_A10G_HOUR")

    sync_jobs: bool = Field(default=False, alias="LSK_SYNC_JOBS")
    max_cpu_cores: float = Field(default=4.0, alias="LSK_MAX_CPU_CORES")
    max_memory_gb: float = Field(default=8.0, alias="LSK_MAX_MEMORY_GB")
    max_gpus: int = Field(default=0, alias="LSK_MAX_GPUS")
    allow_gpu_jobs: bool = Field(default=False, alias="LSK_ALLOW_GPU_JOBS")

    otel_service_name: str = Field(default="lsk-ml-platform", alias="OTEL_SERVICE_NAME")

    def data_dir(self) -> Path:
        path = Path(self.lsk_data_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def database_url(self) -> str:
        if self.lsk_database_url:
            return self.lsk_database_url
        return f"sqlite:///{self.data_dir() / 'lsk.db'}"

    def tracking_uri(self) -> str:
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        return f"sqlite:///{self.data_dir() / 'mlflow.db'}"

    def artifact_root(self) -> Path:
        if self.mlflow_artifact_root:
            path = Path(self.mlflow_artifact_root).resolve()
        else:
            path = self.data_dir() / "mlartifacts"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def artifacts_dir(self) -> Path:
        path = self.data_dir() / "artifacts"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # Allow tests to override data dir before first import usage.
    settings = Settings()
    settings.data_dir()
    return settings


def reset_settings_cache() -> None:
    get_settings.cache_clear()


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
