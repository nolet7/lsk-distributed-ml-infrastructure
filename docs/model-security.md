# Model security and governance

- JWT auth and RBAC (`viewer`, `developer`, `approver`, `admin`)
- Job specs cannot set privileged mode, hostPath, or custom service accounts
- Artifact SHA-256 checksums; load fails on mismatch
- Models stored as `state_dict` / safetensors, loaded with `weights_only=True` where applicable
- Untrusted pickle deserialization is not used for serving
- Evaluation runs in the platform process against registered artifacts
- Dataset and model licenses are recorded
- Audit events are append-only in the control database
- CI: Bandit, pip-audit, Trivy, SBOM
