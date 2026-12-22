# Capacity planning

CPU local profile: 1 Ray worker, 1–2 CPU cores for training, inference concurrency default 8.

GKE starting point (CPU only): 2 × `e2-standard-4`.

GPU: add a tainted pool only after quotas and budgets exist. One vLLM replica typically wants one full GPU unless time-slicing or MIG is explicitly configured.

Kueue nominal quotas in the Helm chart are defaults and must be resized per cluster.
