#!/usr/bin/env bash
# Destroy GCP resources created by deploy-gcp.sh.
set -euo pipefail

if [[ "${CONFIRM_GCP_TEARDOWN:-}" != "yes" ]]; then
  echo "Refusing to destroy resources without CONFIRM_GCP_TEARDOWN=yes"
  exit 1
fi

: "${PROJECT_ID:?set PROJECT_ID}"
: "${REGION:=us-central1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

gcloud config set project "$PROJECT_ID"
helm uninstall lsk-ml --namespace lsk-ml || true
terraform -chdir="$ROOT/infra/terraform/gcp" destroy -auto-approve -var="project_id=${PROJECT_ID}" -var="region=${REGION}"
echo "Teardown complete. Confirm in Cloud Console that GKE, Cloud SQL, GCS, and Artifact Registry are gone."
