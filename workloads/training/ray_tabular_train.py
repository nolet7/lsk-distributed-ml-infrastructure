#!/usr/bin/env python3
"""Ray Train wrapper around the CPU tabular PyTorch trainer.

Workers shard the dataset, synchronize gradients with Ray Train helpers, and
only rank 0 writes shared artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from workloads.training.model import FEATURE_COLUMNS, LABEL_COLUMN, TabularMLP
from workloads.training.tabular_train import load_xy, train_tabular


def _train_loop(config: dict) -> None:
    from ray import train
    from ray.train.torch import prepare_data_loader, prepare_model

    rank = train.get_context().get_world_rank()
    seed = int(config.get("seed", 7))
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)

    csv_path = Path(config["csv_path"])
    output_dir = Path(config["output_dir"])
    epochs = int(config.get("epochs", 12))
    batch_size = int(config.get("batch_size", 64))
    lr = float(config.get("lr", 1e-2))
    hidden = int(config.get("hidden", 48))
    cancel_flag = Path(config["cancel_flag"]) if config.get("cancel_flag") else None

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
    train_loader = prepare_data_loader(train_loader)
    model = prepare_model(TabularMLP(n_features=x.shape[1], hidden=hidden))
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
        train.report(metrics)

        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            module = model.module if hasattr(model, "module") else model
            torch.save(
                {
                    "model_state": module.state_dict(),
                    "scaler_mean": scaler.mean_.tolist(),
                    "scaler_scale": scaler.scale_.tolist(),
                    "hidden": hidden,
                    "n_features": int(x.shape[1]),
                },
                output_dir / "checkpoint.pt",
            )

    if rank != 0:
        return

    module = model.module if hasattr(model, "module") else model
    module.eval()
    weights_path = output_dir / "model.safetensors"
    try:
        from safetensors.torch import save_file

        save_file(module.state_dict(), str(weights_path))
        weights_format = "safetensors"
    except Exception:
        torch.save(module.state_dict(), output_dir / "model.pt")
        weights_format = "state_dict"

    final = history[-1] if history else {}
    payload = {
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
        "duration_seconds": time.time() - started,
        "metrics": final,
        "history": history,
        "ray_train": True,
        "rank0_artifact_writes": True,
    }
    (output_dir / "config.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")


def run_ray_tabular(
    csv_path: Path,
    output_dir: Path,
    *,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1e-2,
    seed: int = 7,
    hidden: int = 48,
    num_workers: int = 1,
    use_gpu: bool = False,
    cancel_flag: Path | None = None,
) -> dict:
    import ray
    from ray.train import RunConfig, ScalingConfig
    from ray.train.torch import TorchTrainer

    output_dir.mkdir(parents=True, exist_ok=True)
    if use_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU training requested but CUDA is not available")

    # Single-worker CPU jobs can use the standalone trainer; multi-worker jobs
    # must shard data and restrict artifact writes to rank 0.
    if num_workers <= 1 and not use_gpu:
        if not ray.is_initialized():
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                num_cpus=2,
                log_to_driver=False,
            )
        trainer = TorchTrainer(
            train_loop_per_worker=_single_worker_loop,
            train_loop_config={
                "csv_path": str(csv_path),
                "output_dir": str(output_dir),
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "seed": seed,
                "hidden": hidden,
                "cancel_flag": str(cancel_flag) if cancel_flag else "",
            },
            scaling_config=ScalingConfig(num_workers=1, use_gpu=False),
            run_config=RunConfig(storage_path=str(output_dir / "ray_results"), name="tabular-cpu"),
        )
        result = trainer.fit()
    else:
        if not ray.is_initialized():
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                num_cpus=max(2, num_workers + 1),
                log_to_driver=False,
            )
        trainer = TorchTrainer(
            train_loop_per_worker=_train_loop,
            train_loop_config={
                "csv_path": str(csv_path),
                "output_dir": str(output_dir),
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "seed": seed,
                "hidden": hidden,
                "cancel_flag": str(cancel_flag) if cancel_flag else "",
            },
            scaling_config=ScalingConfig(num_workers=num_workers, use_gpu=use_gpu),
            run_config=RunConfig(storage_path=str(output_dir / "ray_results"), name="tabular-dist"),
        )
        result = trainer.fit()

    metrics = dict(result.metrics or {})
    config_path = output_dir / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    payload["ray_train"] = True
    payload["ray_metrics"] = {
        k: (float(v) if isinstance(v, (int, float)) else v) for k, v in metrics.items() if k != "config"
    }
    payload["num_workers"] = num_workers
    payload["use_gpu"] = use_gpu
    payload.setdefault("split_seed", seed)
    payload.setdefault("split_test_size", 0.2)
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _single_worker_loop(config: dict) -> None:
    from ray import train

    result = train_tabular(
        Path(config["csv_path"]),
        Path(config["output_dir"]),
        epochs=int(config.get("epochs", 12)),
        batch_size=int(config.get("batch_size", 64)),
        lr=float(config.get("lr", 1e-2)),
        seed=int(config.get("seed", 7)),
        hidden=int(config.get("hidden", 48)),
        cancel_flag=Path(config["cancel_flag"]) if config.get("cancel_flag") else None,
    )
    train.report(result.get("metrics") or {})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.environ.setdefault("RAY_DEDUP_LOGS", "1")
    result = run_ray_tabular(Path(args.data), Path(args.output), epochs=args.epochs, num_workers=args.workers)
    print(json.dumps(result.get("metrics", {}), indent=2))


if __name__ == "__main__":
    main()
