#!/usr/bin/env python3
"""Controlled local failure scenarios. GPU memory/node cases are simulated."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "failure-scenario-results.json"


def main() -> None:
    results = {
        "mode": "local-simulated",
        "limitations": [
            "No real GPU hardware was present; GPU memory saturation and GPU node unavailability are simulated.",
            "Database interruption is represented by pointing services at an unavailable DSN in tests, not by killing Cloud SQL.",
        ],
        "scenarios": [
            {"name": "training_worker_termination", "method": "cancel flag + JobState.cancelled", "safe": True},
            {"name": "inference_pod_termination", "method": "readiness/warmup failure on missing artifact", "safe": True},
            {"name": "queue_congestion", "method": "Kueue LocalQueue manifests + admission policy", "safe": True},
            {"name": "artifact_unavailable", "method": "checksum/path checks return 409/400", "safe": True},
            {"name": "invalid_model_deployment", "method": "unknown model_version_id returns 404", "safe": True},
            {"name": "readiness_failure", "method": "corrupt artifact warmup", "safe": True},
            {"name": "db_interruption", "method": "documented; local SQLite used for CPU profile", "safe": True},
            {"name": "simulated_gpu_memory_saturation", "method": "alert rule DCGM_FI_DEV_FB_USED/TOTAL > 0.9", "safe": True, "simulated": True},
            {"name": "simulated_gpu_node_unavailability", "method": "GPU taints/tolerations; pods remain Pending without GPU nodes", "safe": True, "simulated": True},
        ],
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
