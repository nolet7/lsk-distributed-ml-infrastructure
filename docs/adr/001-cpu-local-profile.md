# ADR 001: CPU-only local profile

## Decision

Default development, CI, and demonstration run on CPU with SQLite, local artifacts, Ray Train CPU workers, PyTorch tabular inference, and a labeled mock LLM.

## Rationale

GPUs are expensive and unavailable in many CI environments. The platform must still exercise the full lifecycle.
