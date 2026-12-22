# Local development

Process stack: `python scripts/run_local_stack.py start`

Docker Compose: `docker compose up -d --build`

kind: `kind create cluster --config deploy/kind/cluster.yaml` then apply CPU manifests. GPU manifests will stay Pending without devices.
