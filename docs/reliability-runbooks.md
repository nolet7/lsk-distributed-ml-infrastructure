# Reliability runbooks

## Training job stuck in running

1. Check job controller logs.
2. Inspect cancel/timeout flags under `$LSK_DATA_DIR/cancel`.
3. Mark cancelled via API if the worker is gone.

## Inference readiness failure

1. Confirm artifact path and `SHA256SUMS`.
2. Call `/internal/warmup/{model_version_id}`.
3. Do not route traffic until `/readyz` succeeds.

## Canary regression

Automatic rollback restores `previous_model_version_id`. Confirm with `GET /v1/deployments/{id}`.

## Database interruption

Local profile uses SQLite. Cloud profile uses Cloud SQL/RDS. Fail closed: APIs return errors rather than skipping auth.
