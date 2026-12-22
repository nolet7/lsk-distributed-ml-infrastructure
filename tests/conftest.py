from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in [
    ROOT / "packages" / "lsk_common" / "src",
    ROOT / "sdk" / "python" / "src",
    ROOT / "services" / "control-plane" / "src",
    ROOT / "services" / "job-controller" / "src",
    ROOT / "services" / "inference-gateway" / "src",
    ROOT / "services" / "model-monitor" / "src",
    ROOT / "services" / "finops" / "src",
    ROOT / "apps" / "ml-portal" / "src",
    ROOT,
]:
    sys.path.insert(0, str(path))


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LSK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LSK_DATABASE_URL", f"sqlite:///{tmp_path / 'data' / 'lsk.db'}")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'data' / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "data" / "mlartifacts"))
    monkeypatch.setenv("LSK_SYNC_JOBS", "1")
    monkeypatch.setenv("MIN_EVAL_ACCURACY", "0.55")
    monkeypatch.setenv("MIN_EVAL_F1", "0.40")
    (tmp_path / "data").mkdir()
    from lsk_common.config import reset_settings_cache
    from lsk_common.db import reset_engine

    reset_settings_cache()
    reset_engine()
    yield tmp_path / "data"
    reset_engine()
    reset_settings_cache()
