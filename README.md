# LSK Distributed ML Infrastructure

Enterprise platform for training, registering, evaluating, deploying, scaling, and monitoring ML and LLM models.

The default development profile is **CPU-only**. GPU execution is optional and requires real NVIDIA hardware plus the GPU Operator. Local LLM responses come from a labeled `cpu-mock-llm` engine and are **not** vLLM or GPU measurements.

## Architecture

```mermaid
flowchart TB
  users[ML Engineers and AI Developers]
  api[ML Platform API and SDK]
  life[Model Lifecycle and Job Controller]
  train[Training Ray / PyTorch]
  registry[Registry MLflow / S3 / GCS]
  infer[Inference vLLM / KServe]
  k8s[Kubernetes GPU and CPU pools]
  obs[Observability and GPU FinOps]
  users --> api --> life
  life --> train
  life --> registry
  life --> infer
  train --> k8s
  registry --> k8s
  infer --> k8s
  k8s --> obs
```

## Quick start (CPU, no Docker required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
make stack-up
make e2e
make benchmark
make stack-down
```

Portal: http://127.0.0.1:8085  
Control plane: http://127.0.0.1:8080  
Local users: `developer` / `developer-local`, `approver` / `approver-local`

## Docker Compose

```bash
docker compose up -d --build
```

## Cloud profiles

- GCP / GKE: `docs/gcp-gcloud-deployment.md` — **does not create resources unless you run the script with confirmation**
- AWS / EKS: `infra/terraform/aws`

## Tests

```bash
make test-unit
make test-integration
make test-failure
make test-e2e
```

## Honesty

Measured CPU results live in `docs/benchmark-report.md` and `docs/e2e-cpu-results.json`. GPU utilization, GPU cost savings, and production LLM throughput are **not** claimed from this CPU environment.
