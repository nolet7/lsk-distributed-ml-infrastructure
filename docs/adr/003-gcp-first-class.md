# ADR 003: First-class GCP/GKE profile

## Decision

Provide Terraform, Helm values, deploy/teardown scripts, and a gcloud guide for GKE, Artifact Registry, GCS, Cloud SQL, and Workload Identity.

## Rationale

The platform must be deployable to Google Cloud without inventing an ad-hoc path. Paid resources are never created automatically.
