SHELL := /bin/bash
ROOT := $(abspath .)
VENV := $(ROOT)/.venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
export PYTHONPATH := $(ROOT)/packages/lsk_common/src:$(ROOT)/sdk/python/src:$(ROOT)/services/control-plane/src:$(ROOT)/services/job-controller/src:$(ROOT)/services/inference-gateway/src:$(ROOT)/services/model-monitor/src:$(ROOT)/services/finops/src:$(ROOT)/apps/ml-portal/src:$(ROOT)
export LSK_DATA_DIR ?= $(ROOT)/.lsk-data
export LSK_DATABASE_URL ?= sqlite:///$(LSK_DATA_DIR)/lsk.db
export MLFLOW_TRACKING_URI ?= sqlite:///$(LSK_DATA_DIR)/mlflow.db

.PHONY: venv install lint typecheck test test-unit test-integration test-e2e test-failure \
	stack-up stack-down e2e benchmark security terraform-validate helm-lint compose-up compose-down \
	train-cpu docs-check

venv:
	python3 -m venv $(VENV)
	$(PIP) install -U pip wheel setuptools

install: venv
	$(PIP) install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu

lint:
	$(VENV)/bin/ruff check packages services sdk workloads tests scripts apps

typecheck:
	$(VENV)/bin/mypy packages/lsk_common/src sdk/python/src --ignore-missing-imports

test-unit:
	$(PY) -m pytest tests/unit tests/contract -q

test-integration:
	$(PY) -m pytest tests/integration -q

test-failure:
	$(PY) -m pytest tests/failure -q

test-e2e:
	$(PY) -m pytest tests/e2e -q -s

test: test-unit test-integration test-failure test-e2e

stack-up:
	$(PY) scripts/run_local_stack.py start

stack-down:
	$(PY) scripts/run_local_stack.py stop

e2e: stack-up
	$(PY) scripts/e2e_cpu_workflow.py

benchmark:
	$(PY) benchmarks/run_cpu_benchmark.py

security:
	$(VENV)/bin/bandit -q -r packages services sdk workloads -x tests || true
	$(VENV)/bin/pip-audit -r requirements.txt || true

terraform-validate:
	terraform -chdir=infra/terraform/gcp init -backend=false
	terraform -chdir=infra/terraform/gcp validate
	terraform -chdir=infra/terraform/aws init -backend=false
	terraform -chdir=infra/terraform/aws validate

helm-lint:
	helm lint deploy/helm/lsk-ml-platform

compose-up:
	docker compose up -d --build

compose-down:
	docker compose down -v

train-cpu:
	$(PY) workloads/synthetic-data/generate.py --output $(LSK_DATA_DIR)/datasets/enterprise-risk/v1
	$(PY) workloads/training/tabular_train.py --data $(LSK_DATA_DIR)/datasets/enterprise-risk/v1/data.csv --output $(LSK_DATA_DIR)/manual-train
