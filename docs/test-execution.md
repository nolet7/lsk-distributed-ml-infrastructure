# Test execution evidence

Captured on the local CPU verification environment (Python 3.12, no NVIDIA GPU).

## Full pytest suite

```
.....................                                                    [100%]
21 passed in 32.68s
```

Covered:

- unit tests (lifecycle states, policy, training, inference, drift)
- API contract tests
- integration lifecycle and promotion gates
- degraded-canary automatic rollback
- failure scenarios (missing artifact, corrupt warmup, checksum mismatch, cancel)
- end-to-end CPU workflow

## End-to-end CPU workflow

`scripts/e2e_cpu_workflow.py` completed:

1. Register dataset
2. Submit Ray Train CPU job → `successful`
3. Track MLflow run `f563286ac470473fb8acc7ae71fccc1c`
4. Register model
5. Holdout evaluation: accuracy 0.5875, F1 0.5742, AUC 0.6895 (320 rows)
6. Approver promotion
7. Staging deploy
8. Tabular prediction (`pytorch-tabular`, CPU)
9. Chat completion (`cpu-mock-llm`)
10. Monitor analyze (`auto_retrain: false`)
11. Rollback → `rolled_back`
12. FinOps refresh (`billed: false`)

## Benchmark smoke

See `docs/benchmark-report.md` and `benchmarks/results/cpu-local.json`.

## IaC

- `terraform validate` succeeded for `infra/terraform/gcp` and `infra/terraform/aws`
- `helm lint deploy/helm/lsk-ml-platform` succeeded
- No `terraform apply` was run; no paid cloud resources were created
