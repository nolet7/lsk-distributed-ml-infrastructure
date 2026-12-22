import importlib.util
from pathlib import Path

from workloads.inference.mock_llm import ENGINE_NAME, MockLLM
from workloads.inference.tabular_engine import TabularEngine
from workloads.training.tabular_train import train_tabular

ROOT = Path(__file__).resolve().parents[2]


def _generate(tmp_path: Path):
    spec = importlib.util.spec_from_file_location(
        "synthetic_generate", ROOT / "workloads" / "synthetic-data" / "generate.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    module.write_dataset(tmp_path / "ds", n_rows=400, seed=3, version="unit")
    return tmp_path / "ds" / "data.csv"


def test_cpu_tabular_train_and_infer(tmp_path):
    csv_path = _generate(tmp_path)
    config = train_tabular(csv_path, tmp_path / "model", epochs=4, batch_size=32, seed=11)
    assert config["device"] == "cpu"
    assert config["split_seed"] == 11
    assert config["metrics"]["val_accuracy"] > 0.5
    engine = TabularEngine(tmp_path / "model")
    pred = engine.predict_row([12, 110, 1, 0, 2, 0.6, 0.2, 1800])
    assert pred["engine"] == "pytorch-tabular"
    assert pred["device"] == "cpu"
    assert pred["prediction"] in (0, 1)


def test_mock_llm_is_labeled_cpu():
    result = MockLLM().generate("hello platform", max_tokens=6)
    assert result["engine"] == ENGINE_NAME
    assert result["gpu"] is False
    assert "not vLLM" in result["disclaimer"]
