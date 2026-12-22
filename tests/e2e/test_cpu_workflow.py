"""End-to-end CPU workflow against the local process stack."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    data = tmp_path_factory.mktemp("e2e-data")
    env = os.environ.copy()
    env["LSK_DATA_DIR"] = str(data)
    env["LSK_DATABASE_URL"] = f"sqlite:///{data / 'lsk.db'}"
    env["MLFLOW_TRACKING_URI"] = f"sqlite:///{data / 'mlflow.db'}"
    env["E2E_OUTPUT"] = str(data / "e2e.json")
    start = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_local_stack.py"), "start"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if start.returncode != 0:
        pytest.fail(f"stack start failed: {start.stdout}\n{start.stderr}")
    yield env
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_local_stack.py"), "stop"],
        cwd=str(ROOT),
        env=env,
        check=False,
    )


def test_full_cpu_workflow(stack):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "e2e_cpu_workflow.py")],
        cwd=str(ROOT),
        env=stack,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    payload_path = Path(stack["E2E_OUTPUT"])
    assert payload_path.exists()
