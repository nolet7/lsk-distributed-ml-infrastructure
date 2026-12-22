# Architecture

## Layers

1. **ML Engineers & AI Developers** use the portal, SDK, and REST API.
2. **ML Platform API & SDK** authenticates with JWT (OIDC-compatible claims) and enforces RBAC.
3. **Model Lifecycle & Job Controller** tracks MLflow runs, promotion policy, and scheduling.
4. **Training / Registry / Inference** execute on Kubernetes CPU and optional GPU pools.
5. **Observability & GPU FinOps** collect Prometheus, Grafana, OpenTelemetry, and DCGM metrics.

```mermaid
flowchart LR
  sdk[Python SDK] --> cp[Control plane]
  cp --> jc[Job controller]
  cp --> ig[Inference gateway]
  cp --> mon[Model monitor]
  cp --> fin[FinOps]
  jc --> ray[Ray Train / PyTorch]
  jc --> mlflow[MLflow]
  ig --> tab[PyTorch tabular CPU]
  ig --> mock[cpu-mock-llm]
  ig --> vllm[vLLM + KServe GPU]
```

## Serving choice

Production LLM serving is **KServe with vLLM** to avoid running two overlapping GPU servers (Ray Serve + vLLM). Local development uses:

- real PyTorch tabular inference on CPU
- a deterministic `cpu-mock-llm` for OpenAI-compatible endpoints

## Lifecycle states

Jobs: `pending`, `running`, `successful`, `failed`, `cancelled`, `timed_out`.

Promotion: `Training -> Registered -> Evaluated -> Approved -> Staging -> Production`.
