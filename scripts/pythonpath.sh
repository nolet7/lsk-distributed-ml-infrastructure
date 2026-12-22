#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/packages/lsk_common/src:${ROOT}/sdk/python/src:${ROOT}/services/control-plane/src:${ROOT}/services/job-controller/src:${ROOT}/services/inference-gateway/src:${ROOT}/services/model-monitor/src:${ROOT}/services/finops/src:${ROOT}:${PYTHONPATH:-}"
export LSK_DATA_DIR="${LSK_DATA_DIR:-${ROOT}/.lsk-data}"
export LSK_DATABASE_URL="${LSK_DATABASE_URL:-sqlite:///${LSK_DATA_DIR}/lsk.db}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///${LSK_DATA_DIR}/mlflow.db}"
export MLFLOW_ARTIFACT_ROOT="${MLFLOW_ARTIFACT_ROOT:-${LSK_DATA_DIR}/mlartifacts}"
