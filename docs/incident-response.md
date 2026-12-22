# Incident response

1. Detect via Prometheus alerts or portal job states.
2. Contain: disable canary, roll back deployment, pause the LocalQueue.
3. Eradicate: restore last approved model, rotate credentials if tokens leaked.
4. Recover: warmup, synthetic probe, watch error budget.
5. Review: audit log, FinOps impact, whether drift alerts were ignored.

Error budget design target (not a demonstrated SLO measurement): 99.5% successful inference on the CPU profile. Actual availability was not measured as a long-running SLO in this verification.
