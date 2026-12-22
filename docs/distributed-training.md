# Distributed training

```mermaid
sequenceDiagram
  participant SDK
  participant CP as Control plane
  participant JC as Job controller
  participant Ray as Ray Train
  participant MLflow
  SDK->>CP: submit training job
  CP->>CP: validate spec and RBAC
  CP->>JC: enqueue
  JC->>Ray: TorchTrainer CPU workers
  Ray->>MLflow: params, metrics, artifacts
  JC->>CP: state successful + model version
```

CPU tabular training uses synthetic enterprise data. Optional transformer fine-tuning uses a local tiny module unless `TRANSFORMER_MODEL_ID` is set.

Retries, cancellation, timeouts, and checkpoints are handled by the job controller.
