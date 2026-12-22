# Known limitations

- Verification in this environment was CPU-only. No NVIDIA GPU was present.
- `cpu-mock-llm` is deterministic and must not be used as a quality or throughput proxy for vLLM.
- Docker Compose is provided; the verified path was the local process stack.
- Ray Train ran locally with one CPU worker.
- Cloud Terraform was validated, not applied.
- MLflow UI is optional; tracking used a local SQLite store during verification.
- Holdout metrics on the synthetic dataset are modest; they are reported as measured.
- Simulated GPU failure scenarios do not exercise real device memory.
