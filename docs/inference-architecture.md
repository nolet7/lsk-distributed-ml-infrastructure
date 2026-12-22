# Inference architecture

- OpenAI-compatible: `/v1/models`, `/v1/chat/completions` (SSE when `stream=true`)
- Tabular REST: `/v1/predict`
- Auth: bearer JWT
- Controls: concurrency limit, timeout, backpressure (HTTP 429), warmup/readiness
- Routing: stable vs canary percent
- Rollback: automatic when canary error rate or p95 latency exceeds config

Local engine labels:

- `pytorch-tabular` on CPU
- `cpu-mock-llm` for chat — **not vLLM**

Production GPU path: KServe InferenceService with vLLM runtime.
