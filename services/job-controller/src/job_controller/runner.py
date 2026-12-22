"""Execute training jobs with retries, cancellation, timeout, and artifact persistence."""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from lsk_common.config import get_settings
from lsk_common.db import ModelVersion, TrainingJob, audit, new_id, session_scope, utcnow
from lsk_common.observability import ACTIVE_JOBS, JOBS
from lsk_common.security import sha256_file, write_checksums
from lsk_common.states import JobState, PromotionStage
from lsk_common.tracking import configure_mlflow, end_run, log_artifact, log_metrics, start_run

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _load_generate():
    import importlib.util

    path = REPO_ROOT / "workloads" / "synthetic-data" / "generate.py"
    spec = importlib.util.spec_from_file_location("synthetic_generate", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dataset_csv(dataset_ref: str | None, work_dir: Path) -> Path:
    settings = get_settings()
    if dataset_ref:
        candidate = Path(dataset_ref)
        if candidate.is_file():
            return candidate
        nested = candidate / "data.csv"
        if nested.exists():
            return nested
        stored = settings.artifacts_dir() / "datasets" / dataset_ref / "data.csv"
        if stored.exists():
            return stored
    generate = _load_generate()
    out = work_dir / "dataset"
    generate.write_dataset(out, n_rows=1600, seed=7, version="job-default")
    return out / "data.csv"


def execute_job(job_id: str) -> None:
    settings = get_settings()
    cancel_flag = settings.data_dir() / "cancel" / f"{job_id}.flag"
    cancel_flag.parent.mkdir(parents=True, exist_ok=True)
    if cancel_flag.exists():
        cancel_flag.unlink()

    with session_scope() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            return
        if job.cancel_requested:
            job.state = JobState.CANCELLED.value
            job.finished_at = utcnow()
            JOBS.labels(state=job.state).inc()
            return
        job.state = JobState.RUNNING.value
        job.started_at = utcnow()
        job.attempt += 1
        spec = json.loads(job.spec_json)
        experiment_id = job.experiment_id
        owner = job.owner
        team = job.team
        timeout_seconds = job.timeout_seconds
        max_retries = int(spec.get("max_retries", 1))
        attempt = job.attempt

    ACTIVE_JOBS.inc()
    work_dir = settings.artifacts_dir() / "jobs" / job_id
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    model_dir = work_dir / "model"
    started = time.time()
    run_id = ""
    try:
        csv_path = _dataset_csv(spec.get("dataset_ref"), work_dir)
        hyper = spec.get("hyperparameters") or {}
        epochs = int(hyper.get("epochs", 10))
        entrypoint = spec.get("entrypoint", "workloads.training.ray_tabular_train")

        configure_mlflow()
        run = start_run(
            experiment_name=f"lsk-{experiment_id}",
            run_name=job_id,
            params={
                "job_id": job_id,
                "entrypoint": entrypoint,
                "epochs": epochs,
                "dataset": str(csv_path),
                "team": team,
            },
        )
        run_id = run.info.run_id

        def _watch_timeout() -> None:
            while time.time() - started < timeout_seconds:
                with session_scope() as session:
                    current = session.get(TrainingJob, job_id)
                    if current is None or current.state != JobState.RUNNING.value:
                        return
                    if current.cancel_requested:
                        cancel_flag.write_text("cancel\n", encoding="utf-8")
                        return
                time.sleep(0.2)
            cancel_flag.write_text("timeout\n", encoding="utf-8")

        watcher = threading.Thread(target=_watch_timeout, daemon=True)
        watcher.start()

        if entrypoint == "workloads.training.transformer_finetune":
            from workloads.training.transformer_finetune import run_finetune

            report = run_finetune(model_dir, steps=int(hyper.get("steps", 10)))
            metrics = {"final_loss": float(report.get("final_loss") or 0.0)}
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "framework": "pytorch-transformer",
                        "task": "causal-lm-demo",
                        "device": report.get("device"),
                        "metrics": metrics,
                        "serialization": "state_dict_only",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        elif entrypoint == "workloads.training.tabular_train":
            from workloads.training.tabular_train import train_tabular

            payload = train_tabular(
                csv_path,
                model_dir,
                epochs=epochs,
                batch_size=int(hyper.get("batch_size", 64)),
                lr=float(hyper.get("lr", 1e-2)),
                seed=int(hyper.get("seed", 7)),
                cancel_flag=cancel_flag,
            )
            metrics = payload.get("metrics") or {}
        else:
            from workloads.training.ray_tabular_train import run_ray_tabular

            payload = run_ray_tabular(
                csv_path,
                model_dir,
                epochs=epochs,
                batch_size=int(hyper.get("batch_size", 64)),
                lr=float(hyper.get("lr", 1e-2)),
                seed=int(hyper.get("seed", 7)),
                num_workers=int(hyper.get("num_workers", 1)),
                use_gpu=int((spec.get("resources") or {}).get("gpus", 0)) > 0,
                cancel_flag=cancel_flag,
            )
            metrics = payload.get("metrics") or {}

        if cancel_flag.exists():
            reason = cancel_flag.read_text(encoding="utf-8").strip()
            state = JobState.TIMED_OUT.value if reason == "timeout" else JobState.CANCELLED.value
            end_run("KILLED")
            with session_scope() as session:
                job = session.get(TrainingJob, job_id)
                assert job is not None
                job.state = state
                job.finished_at = utcnow()
                job.mlflow_run_id = run_id
                job.error = reason
                audit(session, owner, "training.terminal", "training_job", job_id, {"state": state})
            JOBS.labels(state=state).inc()
            return

        write_checksums(model_dir)
        checksum = sha256_file(model_dir / "SHA256SUMS")
        numeric_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if numeric_metrics:
            log_metrics(numeric_metrics)
        for artifact in model_dir.iterdir():
            if artifact.is_file():
                log_artifact(artifact)
        end_run("FINISHED")

        model_id = new_id("mv")
        with session_scope() as session:
            existing = (
                session.query(ModelVersion)
                .filter(ModelVersion.name == spec.get("model_name", "enterprise-risk"))
                .count()
            )
            version = existing + 1
            mv = ModelVersion(
                id=model_id,
                name=spec.get("model_name", "enterprise-risk"),
                version=version,
                stage=PromotionStage.REGISTERED.value,
                artifact_uri=str(model_dir),
                checksum=checksum,
                framework="pytorch",
                task="tabular-classification"
                if entrypoint != "workloads.training.transformer_finetune"
                else "causal-lm-demo",
                license="internal",
                dataset_id=str(spec.get("dataset_id") or ""),
                training_job_id=job_id,
                metrics_json=json.dumps(numeric_metrics),
                owner=owner,
                team=team,
            )
            session.add(mv)
            job = session.get(TrainingJob, job_id)
            assert job is not None
            job.state = JobState.SUCCESSFUL.value
            job.finished_at = utcnow()
            job.mlflow_run_id = run_id
            job.model_version_id = model_id
            job.metrics_json = json.dumps(numeric_metrics)
            audit(
                session,
                owner,
                "training.successful",
                "training_job",
                job_id,
                {"model_version_id": model_id, "metrics": numeric_metrics},
            )
        JOBS.labels(state=JobState.SUCCESSFUL.value).inc()
    except Exception as exc:  # noqa: BLE001
        try:
            end_run("FAILED")
        except Exception:
            pass
        error = f"{exc}\n{traceback.format_exc()}"
        with session_scope() as session:
            job = session.get(TrainingJob, job_id)
            assert job is not None
            if attempt <= max_retries and not job.cancel_requested:
                job.state = JobState.PENDING.value
                job.error = error
                audit(session, owner, "training.retry", "training_job", job_id, {"attempt": attempt})
            else:
                job.state = JobState.FAILED.value
                job.finished_at = utcnow()
                job.error = error
                job.mlflow_run_id = run_id
                audit(session, owner, "training.failed", "training_job", job_id, {"error": str(exc)})
                JOBS.labels(state=JobState.FAILED.value).inc()
    finally:
        ACTIVE_JOBS.dec()


class JobWorker:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            job_id = None
            with session_scope() as session:
                job = (
                    session.query(TrainingJob)
                    .filter(TrainingJob.state == JobState.PENDING.value)
                    .order_by(TrainingJob.created_at.asc())
                    .first()
                )
                if job is not None:
                    job_id = job.id
            if job_id:
                execute_job(job_id)
            else:
                time.sleep(0.2)
