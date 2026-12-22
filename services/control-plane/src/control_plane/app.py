"""Authenticated control-plane API for the ML platform."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from lsk_common.auth import Principal, authenticate_local, get_principal, issue_token, require_role
from lsk_common.config import get_settings
from lsk_common.db import (
    Dataset,
    Deployment,
    Evaluation,
    Experiment,
    ModelVersion,
    Promotion,
    TrainingJob,
    audit,
    get_engine,
    new_id,
    session_scope,
    to_dict,
    utcnow,
)
from lsk_common.observability import instrument_request, metrics_response, setup_tracing
from lsk_common.security import PolicyError, sha256_file, validate_job_spec, validate_safe_name, write_checksums
from lsk_common.states import DeploymentState, JobState, PromotionStage, Role
from lsk_common.tracking import configure_mlflow

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

app = FastAPI(title="LSK ML Platform Control Plane", version="0.1.0")
setup_tracing(app, "lsk-control-plane")


@app.middleware("http")
async def metrics_middleware(request, call_next):  # type: ignore[no-untyped-def]
    return await instrument_request("control-plane", request, call_next)


@app.on_event("startup")
def _startup() -> None:
    get_engine()
    configure_mlflow()


class TokenRequest(BaseModel):
    username: str
    password: str


class DatasetRequest(BaseModel):
    name: str
    version: str = "v1"
    source_dir: str | None = None
    license: str = "CC0-synthetic"
    generate_synthetic: bool = True
    rows: int = Field(default=1600, ge=100, le=20000)
    seed: int = 7


class ExperimentRequest(BaseModel):
    name: str
    description: str = ""


class TrainingRequest(BaseModel):
    experiment_id: str
    dataset_id: str
    model_name: str = "enterprise-risk"
    entrypoint: str = "workloads.training.ray_tabular_train"
    image: str = "lsk/training-cpu:0.1.0"
    hyperparameters: dict = Field(default_factory=lambda: {"epochs": 8})
    resources: dict = Field(default_factory=lambda: {"cpu": 1, "memory_gb": 2, "gpus": 0})
    timeout_seconds: int = 600
    max_retries: int = 1
    priority: str = "normal"


class EvaluationRequest(BaseModel):
    model_version_id: str
    dataset_id: str | None = None


class PromotionRequest(BaseModel):
    model_version_id: str
    to_stage: str
    reason: str = ""


class ApprovalRequest(BaseModel):
    approve: bool
    reason: str = ""


class DeployRequest(BaseModel):
    name: str
    model_version_id: str
    environment: str = "staging"
    strategy: str = "rolling"
    canary_percent: int = Field(default=0, ge=0, le=100)
    shadow: bool = False
    candidate_model_version_id: str | None = None


class PredictRequest(BaseModel):
    deployment_id: str
    features: dict[str, float]


def _http() -> httpx.Client:
    return httpx.Client(timeout=120.0)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "control-plane"}


@app.get("/readyz")
def readyz() -> dict:
    get_engine()
    return {"status": "ready", "service": "control-plane"}


@app.get("/metrics")
def metrics():
    return metrics_response()


@app.post("/v1/auth/token")
def token(body: TokenRequest) -> dict:
    principal = authenticate_local(body.username, body.password)
    return issue_token(principal)


@app.get("/v1/me")
def me(principal: Principal = Depends(get_principal)) -> dict:
    return {"username": principal.username, "role": principal.role.value, "team": principal.team}


@app.post("/v1/datasets")
def register_dataset(
    body: DatasetRequest,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    validate_safe_name(body.name, "dataset name")
    validate_safe_name(body.version, "dataset version")
    settings = get_settings()
    with session_scope() as session:
        existing = (
            session.query(Dataset)
            .filter(Dataset.name == body.name, Dataset.version == body.version)
            .first()
        )
        if existing is not None:
            raise HTTPException(
                status_code=409,
                detail="dataset name/version already registered; versions are immutable",
            )
    dataset_id = new_id("ds")
    dest = settings.artifacts_dir() / "datasets" / dataset_id
    dest.parent.mkdir(parents=True, exist_ok=True)
    if body.generate_synthetic:
        dest.mkdir(parents=True, exist_ok=False)
        import importlib.util

        path = REPO_ROOT / "workloads" / "synthetic-data" / "generate.py"
        spec = importlib.util.spec_from_file_location("synthetic_generate", path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        schema = module.write_dataset(dest, n_rows=body.rows, seed=body.seed, version=body.version)
    else:
        if not body.source_dir:
            raise HTTPException(status_code=422, detail="source_dir required when generate_synthetic is false")
        source = Path(body.source_dir)
        if not source.exists():
            raise HTTPException(status_code=404, detail="source dataset not found")
        shutil.copytree(source, dest)
        schema_path = dest / "schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}
    checksum = sha256_file(dest / "data.csv")
    with session_scope() as session:
        ds = Dataset(
            id=dataset_id,
            name=body.name,
            version=body.version,
            uri=str(dest),
            checksum=checksum,
            schema_json=json.dumps(schema),
            license=body.license,
            owner=principal.username,
            team=principal.team,
        )
        session.add(ds)
        audit(session, principal.username, "dataset.register", "dataset", dataset_id, {"checksum": checksum})
        payload = to_dict(ds)
    return payload


@app.get("/v1/datasets")
def list_datasets(principal: Principal = Depends(get_principal)) -> dict:
    _ = principal
    with session_scope() as session:
        rows = session.query(Dataset).all()
        return {"items": [to_dict(r) for r in rows]}


@app.post("/v1/experiments")
def create_experiment(
    body: ExperimentRequest,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    validate_safe_name(body.name, "experiment name")
    experiment_id = new_id("exp")
    mlflow_id = ""
    try:
        import mlflow

        configure_mlflow()
        mlflow_id = mlflow.create_experiment(
            f"lsk-{experiment_id}",
            artifact_location=str(get_settings().artifact_root() / experiment_id),
        )
    except Exception:
        try:
            import mlflow

            exp = mlflow.get_experiment_by_name(f"lsk-{experiment_id}")
            mlflow_id = exp.experiment_id if exp else ""
        except Exception:
            mlflow_id = ""
    with session_scope() as session:
        exp = Experiment(
            id=experiment_id,
            name=body.name,
            description=body.description,
            owner=principal.username,
            team=principal.team,
            mlflow_experiment_id=str(mlflow_id),
        )
        session.add(exp)
        audit(session, principal.username, "experiment.create", "experiment", experiment_id, {})
        return to_dict(exp)


@app.post("/v1/training/jobs")
def submit_training(
    body: TrainingRequest,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    settings = get_settings()
    try:
        spec = validate_job_spec(
            body.model_dump(),
            allow_gpu=settings.allow_gpu_jobs,
            max_cpu=settings.max_cpu_cores,
            max_memory_gb=settings.max_memory_gb,
            max_gpus=settings.max_gpus,
        )
    except PolicyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    with session_scope() as session:
        experiment = session.get(Experiment, body.experiment_id)
        dataset = session.get(Dataset, body.dataset_id)
        if experiment is None:
            raise HTTPException(status_code=404, detail="experiment not found")
        if dataset is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        spec["dataset_ref"] = dataset.uri
        spec["dataset_id"] = dataset.id
        spec["model_name"] = body.model_name
        spec["experiment_id"] = body.experiment_id
        job_id = new_id("job")
        job = TrainingJob(
            id=job_id,
            experiment_id=body.experiment_id,
            state=JobState.PENDING.value,
            spec_json=json.dumps(spec),
            owner=principal.username,
            team=principal.team,
            timeout_seconds=spec["timeout_seconds"],
        )
        session.add(job)
        audit(session, principal.username, "training.submit", "training_job", job_id, spec)

    try:
        with _http() as client:
            client.post(
                f"{settings.job_controller_url}/internal/jobs/run",
                json={"job_id": job_id},
            )
    except httpx.HTTPError:
        # Worker loop will pick the job up if the controller is running asynchronously.
        pass
    with session_scope() as session:
        job = session.get(TrainingJob, job_id)
        assert job is not None
        return to_dict(job)


@app.get("/v1/training/jobs/{job_id}")
def get_training_job(job_id: str, principal: Principal = Depends(get_principal)) -> dict:
    _ = principal
    with session_scope() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        payload = to_dict(job)
        payload["spec"] = json.loads(job.spec_json)
        return payload


@app.post("/v1/training/jobs/{job_id}/cancel")
def cancel_training(
    job_id: str,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    settings = get_settings()
    try:
        with _http() as client:
            response = client.post(f"{settings.job_controller_url}/internal/jobs/{job_id}/cancel")
            if response.status_code == 404:
                raise HTTPException(status_code=404, detail="job not found")
    except httpx.HTTPError:
        with session_scope() as session:
            job = session.get(TrainingJob, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="job not found") from None
            job.cancel_requested = True
            if job.state == JobState.PENDING.value:
                job.state = JobState.CANCELLED.value
    with session_scope() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        audit(session, principal.username, "training.cancel", "training_job", job_id, {})
        return to_dict(job)


@app.get("/v1/models")
def list_models(principal: Principal = Depends(get_principal)) -> dict:
    _ = principal
    with session_scope() as session:
        rows = session.query(ModelVersion).all()
        return {"items": [to_dict(r) for r in rows]}


@app.post("/v1/models/{model_version_id}/register")
def register_model(
    model_version_id: str,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    with session_scope() as session:
        mv = session.get(ModelVersion, model_version_id)
        if mv is None:
            raise HTTPException(status_code=404, detail="model version not found")
        artifact = Path(mv.artifact_uri)
        if not artifact.exists():
            raise HTTPException(status_code=409, detail="artifact unavailable")
        write_checksums(artifact)
        mv.stage = PromotionStage.REGISTERED.value
        audit(session, principal.username, "model.register", "model_version", mv.id, {"checksum": mv.checksum})
        return to_dict(mv)


@app.post("/v1/evaluations")
def evaluate_model(
    body: EvaluationRequest,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    settings = get_settings()
    eval_id = new_id("eval")
    with session_scope() as session:
        mv = session.get(ModelVersion, body.model_version_id)
        if mv is None:
            raise HTTPException(status_code=404, detail="model version not found")
        dataset_id = body.dataset_id or mv.dataset_id
        dataset = session.get(Dataset, dataset_id) if dataset_id else None
        if dataset is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        csv_path = Path(dataset.uri) / "data.csv"
        evaluation = Evaluation(
            id=eval_id,
            model_version_id=mv.id,
            state=JobState.RUNNING.value,
            owner=principal.username,
        )
        session.add(evaluation)
        session.flush()
        artifact_uri = mv.artifact_uri
        model_id = mv.id

    from workloads.evaluation.evaluate_tabular import evaluate

    report_path = settings.artifacts_dir() / "evaluations" / f"{eval_id}.json"
    try:
        metrics = evaluate(Path(artifact_uri), csv_path, report_path)
        passed = (
            metrics["accuracy"] >= settings.min_eval_accuracy
            and metrics["f1"] >= settings.min_eval_f1
        )
        state = JobState.SUCCESSFUL.value
    except Exception as exc:  # noqa: BLE001
        metrics = {"error": str(exc)}
        passed = False
        state = JobState.FAILED.value

    with session_scope() as session:
        evaluation = session.get(Evaluation, eval_id)
        mv = session.get(ModelVersion, model_id)
        assert evaluation is not None and mv is not None
        evaluation.state = state
        evaluation.metrics_json = json.dumps(metrics)
        evaluation.passed = passed
        evaluation.report_uri = str(report_path)
        evaluation.finished_at = utcnow()
        if passed:
            mv.stage = PromotionStage.EVALUATED.value
            mv.metrics_json = json.dumps(metrics)
        audit(
            session,
            principal.username,
            "model.evaluate",
            "evaluation",
            eval_id,
            {"passed": passed, "metrics": metrics},
        )
        payload = to_dict(evaluation)
        payload["stage"] = mv.stage
        return payload


@app.post("/v1/promotions")
def request_promotion(
    body: PromotionRequest,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    allowed = {s.value for s in PromotionStage}
    if body.to_stage not in allowed:
        raise HTTPException(status_code=422, detail="invalid stage")
    with session_scope() as session:
        mv = session.get(ModelVersion, body.model_version_id)
        if mv is None:
            raise HTTPException(status_code=404, detail="model version not found")
        if body.to_stage in {PromotionStage.APPROVED.value, PromotionStage.STAGING.value, PromotionStage.PRODUCTION.value}:
            if mv.stage not in {
                PromotionStage.EVALUATED.value,
                PromotionStage.APPROVED.value,
                PromotionStage.STAGING.value,
            }:
                raise HTTPException(status_code=409, detail="model must be evaluated before promotion")
        promotion_id = new_id("prm")
        promotion = Promotion(
            id=promotion_id,
            model_version_id=mv.id,
            from_stage=mv.stage,
            to_stage=body.to_stage,
            status="pending",
            requested_by=principal.username,
            reason=body.reason,
        )
        session.add(promotion)
        audit(session, principal.username, "promotion.request", "promotion", promotion_id, body.model_dump())
        return to_dict(promotion)


@app.post("/v1/promotions/{promotion_id}/decide")
def decide_promotion(
    promotion_id: str,
    body: ApprovalRequest,
    principal: Principal = Depends(require_role(Role.APPROVER)),
) -> dict:
    settings = get_settings()
    with session_scope() as session:
        promotion = session.get(Promotion, promotion_id)
        if promotion is None:
            raise HTTPException(status_code=404, detail="promotion not found")
        if promotion.status != "pending":
            raise HTTPException(status_code=409, detail="promotion already decided")
        mv = session.get(ModelVersion, promotion.model_version_id)
        assert mv is not None
        if body.approve:
            latest_eval = (
                session.query(Evaluation)
                .filter(Evaluation.model_version_id == mv.id)
                .order_by(Evaluation.created_at.desc())
                .first()
            )
            if latest_eval is None or not latest_eval.passed:
                raise HTTPException(status_code=409, detail="evaluation gate failed")
            metrics = json.loads(latest_eval.metrics_json or "{}")
            if metrics.get("accuracy", 0) < settings.min_eval_accuracy:
                raise HTTPException(status_code=409, detail="accuracy below minimum")
            promotion.status = "approved"
            mv.approved = True
            mv.stage = promotion.to_stage
            if promotion.to_stage == PromotionStage.APPROVED.value:
                mv.alias = "approved"
        else:
            promotion.status = "rejected"
            mv.stage = PromotionStage.REJECTED.value
        promotion.decided_by = principal.username
        promotion.decided_at = utcnow()
        promotion.reason = body.reason or promotion.reason
        audit(
            session,
            principal.username,
            "promotion.decide",
            "promotion",
            promotion_id,
            {"approve": body.approve, "stage": mv.stage},
        )
        payload = to_dict(promotion)
        payload["model_stage"] = mv.stage
        return payload


@app.post("/v1/deployments")
def deploy_model(
    body: DeployRequest,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    settings = get_settings()
    if body.environment == "production" and not principal.has_at_least(Role.APPROVER):
        raise HTTPException(status_code=403, detail="production deployment requires approver role")
    with session_scope() as session:
        mv = session.get(ModelVersion, body.model_version_id)
        if mv is None:
            raise HTTPException(status_code=404, detail="model version not found")
        if not mv.approved:
            raise HTTPException(status_code=409, detail="model must be approved before deployment")
        if body.environment == "production" and mv.stage not in {
            PromotionStage.APPROVED.value,
            PromotionStage.STAGING.value,
            PromotionStage.PRODUCTION.value,
        }:
            raise HTTPException(status_code=409, detail="unapproved model cannot be promoted to production")
        if mv.stage not in {
            PromotionStage.APPROVED.value,
            PromotionStage.STAGING.value,
            PromotionStage.PRODUCTION.value,
        }:
            raise HTTPException(status_code=409, detail="model is not eligible for deployment")
        if body.candidate_model_version_id:
            candidate = session.get(ModelVersion, body.candidate_model_version_id)
            if candidate is None:
                raise HTTPException(status_code=404, detail="candidate model not found")
            if not candidate.approved:
                raise HTTPException(status_code=409, detail="candidate model must be approved")
        if not Path(mv.artifact_uri).exists():
            raise HTTPException(status_code=409, detail="artifact unavailable")
        deployment_id = new_id("dep")
        deployment = Deployment(
            id=deployment_id,
            name=body.name,
            model_version_id=mv.id,
            previous_model_version_id=mv.id,
            candidate_model_version_id=body.candidate_model_version_id or "",
            environment=body.environment,
            state=DeploymentState.PENDING.value,
            strategy=body.strategy,
            canary_percent=body.canary_percent,
            shadow=body.shadow,
            engine=settings.inference_engine,
            owner=principal.username,
            team=principal.team,
        )
        session.add(deployment)
        audit(session, principal.username, "deployment.create", "deployment", deployment_id, body.model_dump())
        model_version_id = mv.id
        deploy_environment = body.environment

    try:
        with _http() as client:
            warm = client.post(f"{settings.inference_gateway_url}/internal/warmup/{model_version_id}")
            if warm.status_code >= 400:
                with session_scope() as session:
                    deployment = session.get(Deployment, deployment_id)
                    assert deployment is not None
                    deployment.state = DeploymentState.FAILED.value
                raise HTTPException(status_code=409, detail=f"readiness failure: {warm.text}")
    except httpx.HTTPError as exc:
        with session_scope() as session:
            deployment = session.get(Deployment, deployment_id)
            assert deployment is not None
            deployment.state = DeploymentState.FAILED.value
        raise HTTPException(status_code=503, detail=f"inference gateway unavailable: {exc}") from exc

    with session_scope() as session:
        deployment = session.get(Deployment, deployment_id)
        assert deployment is not None
        deployment.state = DeploymentState.SUCCESSFUL.value
        deployment.updated_at = utcnow()
        mv = session.get(ModelVersion, model_version_id)
        if mv is not None and deploy_environment == "staging" and mv.approved:
            mv.stage = PromotionStage.STAGING.value
        if mv is not None and deploy_environment == "production" and mv.approved:
            mv.stage = PromotionStage.PRODUCTION.value
        return to_dict(deployment)


@app.get("/v1/deployments/{deployment_id}")
def get_deployment(deployment_id: str, principal: Principal = Depends(get_principal)) -> dict:
    _ = principal
    with session_scope() as session:
        deployment = session.get(Deployment, deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="deployment not found")
        return to_dict(deployment)


@app.post("/v1/predict")
def predict(body: PredictRequest, principal: Principal = Depends(get_principal)) -> dict:
    settings = get_settings()
    token_header = {"Authorization": f"Bearer {_service_token(principal)}"}
    try:
        with _http() as client:
            response = client.post(
                f"{settings.inference_gateway_url}/v1/predict",
                json=body.model_dump(),
                headers=token_header,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=response.text)
    return response.json()


def _service_token(principal: Principal) -> str:
    return issue_token(principal)["access_token"]


@app.post("/v1/deployments/{deployment_id}/rollback")
def rollback(
    deployment_id: str,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    with session_scope() as session:
        deployment = session.get(Deployment, deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="deployment not found")
        restored = deployment.previous_model_version_id or deployment.model_version_id
        deployment.model_version_id = restored
        deployment.candidate_model_version_id = ""
        deployment.canary_percent = 0
        deployment.state = DeploymentState.ROLLED_BACK.value
        deployment.updated_at = utcnow()
        audit(session, principal.username, "deployment.rollback", "deployment", deployment_id, {"restored": restored})
        return to_dict(deployment)


@app.post("/v1/deployments/{deployment_id}/canary")
def start_canary(
    deployment_id: str,
    candidate_model_version_id: str,
    canary_percent: int = 50,
    principal: Principal = Depends(require_role(Role.DEVELOPER)),
) -> dict:
    with session_scope() as session:
        deployment = session.get(Deployment, deployment_id)
        candidate = session.get(ModelVersion, candidate_model_version_id)
        if deployment is None or candidate is None:
            raise HTTPException(status_code=404, detail="deployment or candidate not found")
        if deployment.environment == "production" and not principal.has_at_least(Role.APPROVER):
            raise HTTPException(status_code=403, detail="production canary requires approver role")
        if not candidate.approved:
            raise HTTPException(status_code=409, detail="canary candidate must be approved")
        if not Path(candidate.artifact_uri).exists():
            raise HTTPException(status_code=409, detail="candidate artifact unavailable")
        deployment.previous_model_version_id = deployment.model_version_id
        deployment.candidate_model_version_id = candidate.id
        deployment.canary_percent = canary_percent
        deployment.strategy = "canary"
        deployment.request_count = 0
        deployment.error_count = 0
        deployment.latency_ms_sum = 0.0
        deployment.updated_at = utcnow()
        audit(
            session,
            principal.username,
            "deployment.canary",
            "deployment",
            deployment_id,
            {"candidate": candidate.id, "percent": canary_percent},
        )
        return to_dict(deployment)


@app.get("/v1/audit")
def list_audit(principal: Principal = Depends(require_role(Role.APPROVER))) -> dict:
    from lsk_common.db import AuditEvent

    _ = principal
    with session_scope() as session:
        rows = session.query(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(200).all()
        return {"items": [to_dict(r) for r in rows]}


@app.get("/v1/overview")
def overview(principal: Principal = Depends(get_principal)) -> dict:
    _ = principal
    with session_scope() as session:
        return {
            "datasets": session.query(Dataset).count(),
            "experiments": session.query(Experiment).count(),
            "jobs": session.query(TrainingJob).count(),
            "models": session.query(ModelVersion).count(),
            "deployments": session.query(Deployment).count(),
            "jobs_by_state": {
                state.value: session.query(TrainingJob).filter(TrainingJob.state == state.value).count()
                for state in JobState
            },
        }
