# GPU cost model

FinOps uses configurable hourly prices:

- GCP CPU / T4 / L4
- AWS CPU / T4 / A10G

Tracked quantities: CPU hours, GPU hours, job duration, inference requests, tokens, estimated cost per job and deployment.

**Estimated vs billed:** the service sets `billed=false`. Cloud invoices are authoritative.

Local CPU mock LLM token cost is recorded as usage, not as GPU token economics.

Underutilized GPU allocations are those with GPU hours but no useful work; on this CPU verification run, GPU hours are zero.
