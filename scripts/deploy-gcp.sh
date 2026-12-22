#!/usr/bin/env bash
# Deploy LSK ML platform to GKE. This script CREATES PAID GCP RESOURCES.
# It will not run unless CONFIRM_GCP_DEPLOY=yes is set.
set -euo pipefail

if [[ "${CONFIRM_GCP_DEPLOY:-}" != "yes" ]]; then
  echo "Refusing to create paid GCP resources."
  echo "Read docs/gcp-gcloud-deployment.md, then rerun with CONFIRM_GCP_DEPLOY=yes"
  exit 1
fi

: "${PROJECT_ID:?set PROJECT_ID}"
: "${REGION:=us-central1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

gcloud config set project "$PROJECT_ID"
gcloud services enable compute.googleapis.com container.googleapis.com artifactregistry.googleapis.com sqladmin.googleapis.com servicenetworking.googleapis.com

terraform -chdir="$ROOT/infra/terraform/gcp" init
terraform -chdir="$ROOT/infra/terraform/gcp" apply -var="project_id=${PROJECT_ID}" -var="region=${REGION}" -var="enable_gpu_pool=${ENABLE_GPU_POOL:-false}"

gcloud container clusters get-credentials "${CLUSTER_NAME:-lsk-ml-gke}" --region "$REGION" --project "$PROJECT_ID"

if [[ "${ENABLE_GPU_POOL:-false}" == "true" ]]; then
  kubectl apply -f https://raw.githubusercontent.com/GoogleCloudPlatform/container-engine-accelerators/master/nvidia-driver-installer/cos/daemonset-preloaded.yaml || true
  echo "Install NVIDIA GPU Operator per docs/gpu-scheduling.md before scheduling GPU pods."
fi

helm upgrade --install lsk-ml "$ROOT/deploy/helm/lsk-ml-platform" \
  -f "$ROOT/deploy/helm/values-gcp.yaml" \
  --namespace lsk-ml --create-namespace

echo "Deploy submitted. Verify with: kubectl -n lsk-ml get pods"
