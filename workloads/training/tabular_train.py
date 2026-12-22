#!/usr/bin/env python3
"""CPU-compatible PyTorch training loop for the synthetic enterprise dataset."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from workloads.training.model import FEATURE_COLUMNS, LABEL_COLUMN, TabularMLP


def load_xy(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(csv_path)
    x = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = frame[LABEL_COLUMN].to_numpy(dtype=np.int64)
    return x, y


def train_tabular(
    csv_path: Path,
    output_dir: Path,
    *,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 1e-2,
    seed: int = 7,
    hidden: int = 48,
    cancel_flag: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    x, y = load_xy(csv_path)
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    model = TabularMLP(n_features=x.shape[1], hidden=hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    class_counts = np.bincount(y_train, minlength=2).astype(np.float32)
    class_weights = class_counts.sum() / np.clip(class_counts * 2.0, 1.0, None)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))

    history: list[dict] = []
    started = time.time()
    cancelled = False
    for epoch in range(1, epochs + 1):
        if cancel_flag is not None and cancel_flag.exists():
            cancelled = True
            break
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(x_val))
            val_prob = torch.softmax(val_logits, dim=1)[:, 1].numpy()
            val_pred = val_logits.argmax(dim=1).numpy()
        metrics = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_batches, 1),
            "val_accuracy": float(accuracy_score(y_val, val_pred)),
            "val_f1": float(f1_score(y_val, val_pred, zero_division=0)),
            "val_auc": float(roc_auc_score(y_val, val_prob)) if len(set(y_val)) > 1 else 0.0,
        }
        history.append(metrics)
        from safetensors.torch import save_file

        save_file(model.state_dict(), str(output_dir / "checkpoint.safetensors"))
        (output_dir / "checkpoint.json").write_text(
            json.dumps(
                {
                    "scaler_mean": scaler.mean_.tolist(),
                    "scaler_scale": scaler.scale_.tolist(),
                    "hidden": hidden,
                    "n_features": int(x.shape[1]),
                }
            )
            + "\n",
            encoding="utf-8",
        )

    duration = time.time() - started
    final = history[-1] if history else {}
    model.eval()
    weights_path = output_dir / "model.safetensors"
    try:
        from safetensors.torch import save_file

        save_file(model.state_dict(), str(weights_path))
        weights_format = "safetensors"
    except Exception as exc:
        raise RuntimeError("safetensors serialization is required") from exc

    config = {
        "framework": "pytorch",
        "task": "tabular-classification",
        "features": FEATURE_COLUMNS,
        "label": LABEL_COLUMN,
        "hidden": hidden,
        "n_features": int(x.shape[1]),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "weights_format": weights_format,
        "serialization": "state_dict_only",
        "device": "cpu",
        "split_seed": seed,
        "split_test_size": 0.2,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "cancelled": cancelled,
        "duration_seconds": duration,
        "metrics": final,
        "history": history,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = train_tabular(
        Path(args.data),
        Path(args.output),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
