"""Artifact integrity, safe serialization, and workload policy checks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

SAFE_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
ALLOWED_ENTRYPOINTS = {
    "workloads.training.tabular_train",
    "workloads.training.ray_tabular_train",
    "workloads.training.transformer_finetune",
    "workloads.evaluation.evaluate_tabular",
}
ALLOWED_IMAGES = {
    "lsk/training-cpu:0.1.0",
    "lsk/training-gpu:0.1.0",
    "lsk/inference-cpu:0.1.0",
    "lsk/inference-gpu:0.1.0",
}
FORBIDDEN_SPEC_KEYS = {
    "privileged",
    "host_path",
    "hostPath",
    "host_network",
    "hostNetwork",
    "service_account",
    "serviceAccount",
    "capabilities",
    "docker_socket",
}


class PolicyError(ValueError):
    """Raised when a submitted workload violates platform policy."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_checksums(directory: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rel = str(path.relative_to(directory))
            checksums[rel] = sha256_file(path)
    sums_path = directory / "SHA256SUMS"
    lines = [f"{digest}  {name}" for name, digest in checksums.items()]
    sums_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return checksums


def verify_checksums(directory: Path) -> None:
    sums_path = directory / "SHA256SUMS"
    if not sums_path.exists():
        raise PolicyError(f"missing SHA256SUMS in {directory}")
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        target = directory / name.strip()
        if not target.exists():
            raise PolicyError(f"artifact missing: {name}")
        actual = sha256_file(target)
        if actual != digest:
            raise PolicyError(f"checksum mismatch for {name}")


def validate_safe_name(value: str, field: str) -> str:
    if not SAFE_NAME.match(value):
        raise PolicyError(f"invalid {field}: {value!r}")
    return value


def validate_job_spec(spec: dict[str, Any], *, allow_gpu: bool, max_cpu: float, max_memory_gb: float, max_gpus: int) -> dict[str, Any]:
    """Reject privilege-escalation attempts and unbounded resource requests."""
    for key in FORBIDDEN_SPEC_KEYS:
        if key in spec:
            raise PolicyError(f"forbidden job spec field: {key}")

    entrypoint = spec.get("entrypoint", "workloads.training.ray_tabular_train")
    if entrypoint not in ALLOWED_ENTRYPOINTS:
        raise PolicyError(f"entrypoint not approved: {entrypoint}")

    image = spec.get("image", "lsk/training-cpu:0.1.0")
    if image not in ALLOWED_IMAGES:
        raise PolicyError(f"image not approved: {image}")

    resources = spec.get("resources") or {}
    cpu = float(resources.get("cpu", 1))
    memory_gb = float(resources.get("memory_gb", 1))
    gpus = int(resources.get("gpus", 0))
    if cpu <= 0 or cpu > max_cpu:
        raise PolicyError(f"cpu request {cpu} exceeds policy max {max_cpu}")
    if memory_gb <= 0 or memory_gb > max_memory_gb:
        raise PolicyError(f"memory request {memory_gb}Gi exceeds policy max {max_memory_gb}")
    if gpus < 0:
        raise PolicyError("gpus cannot be negative")
    if gpus > 0 and not allow_gpu:
        raise PolicyError("GPU jobs are disabled in this environment")
    if gpus > max_gpus:
        raise PolicyError(f"gpu request {gpus} exceeds policy max {max_gpus}")

    timeout = int(spec.get("timeout_seconds", 600))
    if timeout < 5 or timeout > 86400:
        raise PolicyError("timeout_seconds must be between 5 and 86400")

    retries = int(spec.get("max_retries", 1))
    if retries < 0 or retries > 5:
        raise PolicyError("max_retries must be between 0 and 5")

    dataset_ref = spec.get("dataset_ref")
    if dataset_ref is not None and not isinstance(dataset_ref, str):
        raise PolicyError("dataset_ref must be a string")

    return {
        "entrypoint": entrypoint,
        "image": image,
        "resources": {"cpu": cpu, "memory_gb": memory_gb, "gpus": gpus},
        "timeout_seconds": timeout,
        "max_retries": retries,
        "dataset_ref": dataset_ref,
        "hyperparameters": spec.get("hyperparameters") or {},
        "experiment_id": spec.get("experiment_id"),
        "priority": spec.get("priority", "normal"),
    }


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
