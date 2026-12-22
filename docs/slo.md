# SLOs

| SLO | Design target | Demonstrated in this repo |
| --- | --- | --- |
| Control plane availability | 99.5% | Not measured over a long window |
| Inference success rate | 99.0% | CPU benchmark smoke: 40/40 successful mock requests |
| Training job completion | 95% of submitted CPU jobs | E2E CPU job reached `successful` |
| Rollback time | < 1 minute after threshold | Canary unit/integration test observed rollback after threshold breach |

Synthetic probes: `/healthz`, `/readyz`, and the e2e workflow.
