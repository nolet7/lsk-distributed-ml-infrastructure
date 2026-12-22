"""Real PyTorch tabular inference engine (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from workloads.training.model import FEATURE_COLUMNS, TabularMLP


class TabularEngine:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"missing config.json in {model_dir}")
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        n_features = int(self.config.get("n_features", 8))
        hidden = int(self.config.get("hidden", 32))
        self.model = TabularMLP(n_features=n_features, hidden=hidden)
        self._load_weights()
        self.model.eval()
        self.mean = np.array(self.config["scaler_mean"], dtype=np.float32)
        self.scale = np.array(self.config["scaler_scale"], dtype=np.float32)
        self.features = self.config.get("features", FEATURE_COLUMNS)
        self.degraded = bool(self.config.get("degraded", False))

    def _load_weights(self) -> None:
        safetensors_path = self.model_dir / "model.safetensors"
        pt_path = self.model_dir / "model.pt"
        if safetensors_path.exists():
            from safetensors.torch import load_file

            state = load_file(str(safetensors_path))
            self.model.load_state_dict(state)
            return
        if pt_path.exists():
            state = torch.load(pt_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            return
        raise FileNotFoundError(f"no safe weights found in {self.model_dir}")

    def predict_row(self, values: list[float]) -> dict:
        if self.degraded:
            # Intentionally slow/poor candidate used by rollback tests.
            import time

            time.sleep(0.60)
            return {
                "prediction": 1,
                "probability": 0.99,
                "engine": "pytorch-tabular-degraded",
                "device": "cpu",
            }
        array = np.array(values, dtype=np.float32)
        scaled = (array - self.mean) / np.clip(self.scale, 1e-6, None)
        tensor = torch.from_numpy(scaled).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
            prob = torch.softmax(logits, dim=1)[0, 1].item()
            pred = int(logits.argmax(dim=1).item())
        return {
            "prediction": pred,
            "probability": float(prob),
            "engine": "pytorch-tabular",
            "device": "cpu",
        }

    def predict_features(self, features: dict) -> dict:
        values = [float(features[name]) for name in self.features]
        return self.predict_row(values)
