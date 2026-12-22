#!/usr/bin/env python3
"""Start the local CPU-only service stack as background processes."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / ".lsk-run"
DATA_DIR = Path(os.environ.get("LSK_DATA_DIR", ROOT / ".lsk-data"))

SERVICES = [
    ("job-controller", "job_controller.app:app", 8081),
    ("inference-gateway", "inference_gateway.app:app", 8082),
    ("model-monitor", "model_monitor.app:app", 8083),
    ("finops", "finops.app:app", 8084),
    ("control-plane", "control_plane.app:app", 8080),
    ("ml-portal", None, 8085),
]


def pythonpath() -> str:
    parts = [
        ROOT / "packages" / "lsk_common" / "src",
        ROOT / "sdk" / "python" / "src",
        ROOT / "services" / "control-plane" / "src",
        ROOT / "services" / "job-controller" / "src",
        ROOT / "services" / "inference-gateway" / "src",
        ROOT / "services" / "model-monitor" / "src",
        ROOT / "services" / "finops" / "src",
        ROOT,
    ]
    return os.pathsep.join(str(p) for p in parts)


def env() -> dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    merged = os.environ.copy()
    merged["PYTHONPATH"] = pythonpath()
    merged["LSK_DATA_DIR"] = str(DATA_DIR)
    merged["LSK_DATABASE_URL"] = f"sqlite:///{DATA_DIR / 'lsk.db'}"
    merged["MLFLOW_TRACKING_URI"] = f"sqlite:///{DATA_DIR / 'mlflow.db'}"
    merged["MLFLOW_ARTIFACT_ROOT"] = str(DATA_DIR / "mlartifacts")
    merged.setdefault("LSK_SYNC_JOBS", "0")
    merged.setdefault("CONTROL_PLANE_URL", "http://127.0.0.1:8080")
    merged.setdefault("JOB_CONTROLLER_URL", "http://127.0.0.1:8081")
    merged.setdefault("INFERENCE_GATEWAY_URL", "http://127.0.0.1:8082")
    merged.setdefault("MODEL_MONITOR_URL", "http://127.0.0.1:8083")
    merged.setdefault("FINOPS_URL", "http://127.0.0.1:8084")
    return merged


def start() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stop()
    procs = []
    for name, module, port in SERVICES:
        log = open(RUN_DIR / f"{name}.log", "w", encoding="utf-8")
        if name == "ml-portal":
            cmd = [
                sys.executable,
                "-m",
                "uvicorn",
                "portal_app:app",
                "--app-dir",
                str(ROOT / "apps" / "ml-portal" / "src"),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
        else:
            cmd = [
                sys.executable,
                "-m",
                "uvicorn",
                module,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env(), stdout=log, stderr=subprocess.STDOUT)
        (RUN_DIR / f"{name}.pid").write_text(str(proc.pid), encoding="utf-8")
        procs.append(proc)
    wait_ready()
    print("local stack ready")
    for name, _module, port in SERVICES:
        print(f"  {name}: http://127.0.0.1:{port}")


def wait_ready(timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    urls = [
        "http://127.0.0.1:8080/readyz",
        "http://127.0.0.1:8081/readyz",
        "http://127.0.0.1:8082/readyz",
        "http://127.0.0.1:8083/readyz",
        "http://127.0.0.1:8084/readyz",
        "http://127.0.0.1:8085/healthz",
    ]
    while time.time() < deadline:
        try:
            if all(httpx.get(url, timeout=1.0).status_code == 200 for url in urls):
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    details = []
    for log_path in sorted(RUN_DIR.glob("*.log")):
        details.append(f"===== {log_path.name} =====\n{log_path.read_text(encoding='utf-8', errors='replace')}")
    raise RuntimeError("local stack failed to become ready\n" + "\n".join(details))


def stop() -> None:
    if not RUN_DIR.exists():
        return
    for pid_file in RUN_DIR.glob("*.pid"):
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, ValueError):
            pass
        pid_file.unlink(missing_ok=True)
    time.sleep(0.4)


def main() -> None:
    action = sys.argv[1] if len(sys.argv) > 1 else "start"
    if action == "start":
        start()
    elif action == "stop":
        stop()
        print("local stack stopped")
    elif action == "restart":
        stop()
        start()
    else:
        raise SystemExit("usage: run_local_stack.py [start|stop|restart]")


if __name__ == "__main__":
    main()
