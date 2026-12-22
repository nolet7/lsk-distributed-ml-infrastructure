# ADR 002: KServe + vLLM for GPU LLM serving

## Decision

Use KServe with a vLLM runtime for production LLM inference. Do not also run Ray Serve for the same models.

## Rationale

Avoid overlapping serving stacks. Keep Ray for distributed training.
