# GCP / GKE deployment and teardown (`gcloud`)

This guide is the first-class Google Cloud profile. **Nothing in this repository creates paid GCP resources automatically.** Terraform and `scripts/deploy-gcp.sh` run only when you execute them.

## What gets created

| Component | Purpose |
| --- | --- |
| VPC + subnet + Cloud NAT | Private GKE nodes |
| GKE cluster | CPU node pool by default |
| Optional GPU node pool | T4 (or configured accelerator), tainted `nvidia.com/gpu=present:NoSchedule` |
| Artifact Registry | Container images |
| GCS bucket | Artifact / model store (S3-compatible access via interoperability or native GCS) |
| Cloud SQL PostgreSQL 16 | Private IP control-plane database |
| Workload Identity | GSA `lsk-ml-workload` bound to KSA `lsk-ml/lsk-ml` |

GPU pool is **off** unless `enable_gpu_pool=true`.

## Prerequisites

```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT
```

Install: `gcloud`, `terraform` (>= 1.6), `kubectl`, `helm`.

Enable billing on the project. Set a budget in Cloud Billing before applying.

## Cost controls

- Keep `enable_gpu_pool=false` until you need GPUs.
- Use `e2-standard-4` CPU nodes for the control plane.
- GCS lifecycle rules and Cloud SQL backups are enabled; delete the project resources with the teardown script when finished.
- FinOps service reports **estimated** cost from `PRICE_GCP_*` inputs, not invoices.

### Rough monthly estimate (us-central1, on-demand, order-of-magnitude)

These are planning figures, not quotes:

- 2 × `e2-standard-4` GKE nodes: about $0.13–$0.20/hour combined depending on sustained-use discounts
- Cloud SQL `db-custom-2-7680`: typically tens of USD per month
- GCS + Artifact Registry: usually small relative to compute
- Optional 1 × T4 GPU node: GPU SKU plus `n1-standard-8`; often the dominant cost

Confirm current prices in the Google Cloud Pricing Calculator before apply.

## Step-by-step deploy

```bash
cd infra/terraform/gcp
cp terraform.tfvars.example terraform.tfvars
# edit project_id
terraform init
terraform plan -var="project_id=YOUR_GCP_PROJECT"
terraform apply -var="project_id=YOUR_GCP_PROJECT"   # creates paid resources
```

Or:

```bash
export PROJECT_ID=YOUR_GCP_PROJECT
export REGION=us-central1
CONFIRM_GCP_DEPLOY=yes ./scripts/deploy-gcp.sh
```

Then:

```bash
gcloud container clusters get-credentials lsk-ml-gke --region us-central1 --project YOUR_GCP_PROJECT
kubectl get nodes -L pool
```

### Optional GPU pool

```bash
terraform apply -var="project_id=YOUR_GCP_PROJECT" -var="enable_gpu_pool=true"
```

Install NVIDIA GPU Operator or GKE GPU drivers, then:

```bash
kubectl apply -f deploy/kuberay/raycluster-gpu.yaml
kubectl apply -f deploy/kserve/inferenceservice-vllm-gpu.yaml
```

Simulated GPU scheduling on CPU nodes is **not** verified GPU execution.

### Images

```bash
gcloud auth configure-docker REGION-docker.pkg.dev
docker build -f docker/Dockerfile.service -t REGION-docker.pkg.dev/PROJECT/lsk-ml/platform:0.1.0 .
docker push REGION-docker.pkg.dev/PROJECT/lsk-ml/platform:0.1.0
```

Update `deploy/helm/values-gcp.yaml` with project, region, and Workload Identity annotation, then:

```bash
helm upgrade --install lsk-ml deploy/helm/lsk-ml-platform -f deploy/helm/values-gcp.yaml -n lsk-ml --create-namespace
```

## Teardown

```bash
export PROJECT_ID=YOUR_GCP_PROJECT
CONFIRM_GCP_TEARDOWN=yes ./scripts/teardown-gcp.sh
```

Manual equivalent:

```bash
helm uninstall lsk-ml -n lsk-ml
terraform -chdir=infra/terraform/gcp destroy -var="project_id=YOUR_GCP_PROJECT"
gcloud container clusters list
gcloud sql instances list
gcloud storage ls
```

Confirm the GKE cluster, Cloud SQL instance, GCS bucket, Artifact Registry repo, VPC, and NAT are gone so billing stops.
