"""MLflow experiment tracking helpers with a local SQLite fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lsk_common.config import get_settings


def configure_mlflow() -> str:
    settings = get_settings()
    uri = settings.tracking_uri()
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        artifact_root = settings.artifact_root()
        artifact_root.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return uri


def start_run(experiment_name: str, run_name: str, params: dict[str, Any] | None = None):
    configure_mlflow()
    import mlflow

    mlflow.set_experiment(experiment_name)
    run = mlflow.start_run(run_name=run_name)
    if params:
        mlflow.log_params({k: str(v) for k, v in params.items()})
    return run


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    import mlflow

    mlflow.log_metrics(metrics, step=step)


def log_artifact(path: Path) -> None:
    import mlflow

    mlflow.log_artifact(str(path))


def end_run(status: str = "FINISHED") -> None:
    import mlflow

    mlflow.end_run(status=status)


def register_model_version(name: str, artifact_uri: str, run_id: str) -> str:
    """Register a model version in MLflow; return the MLflow version string."""
    from mlflow.tracking import MlflowClient

    configure_mlflow()
    client = MlflowClient()
    try:
        client.create_registered_model(name)
    except Exception:
        pass
    mv = client.create_model_version(name=name, source=artifact_uri, run_id=run_id)
    return str(mv.version)
