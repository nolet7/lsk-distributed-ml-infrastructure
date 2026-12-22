#!/usr/bin/env python3
"""Ray Train wrapper around the CPU tabular PyTorch trainer.

Uses Ray Train TorchTrainer with CPU workers. GPU workers are selected only when
CUDA is actually available and the job spec requests GPUs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from workloads.training.tabular_train import train_tabular


def _train_loop(config: dict) -> None:
    from ray import train

    result = train_tabular(
        Path(config["csv_path"]),
        Path(config["output_dir"]),
        epochs=int(config.get("epochs", 12)),
        batch_size=int(config.get("batch_size", 64)),
        lr=float(config.get("lr", 1e-2)),
        seed=int(config.get("seed", 7)),
        hidden=int(config.get("hidden", 32)),
        cancel_flag=Path(config["cancel_flag"]) if config.get("cancel_flag") else None,
    )
    train.report(result.get("metrics") or {})


def run_ray_tabular(
    csv_path: Path,
    output_dir: Path,
    *,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1e-2,
    seed: int = 7,
    hidden: int = 32,
    num_workers: int = 1,
    use_gpu: bool = False,
    cancel_flag: Path | None = None,
) -> dict:
    import ray
    from ray.train import RunConfig, ScalingConfig
    from ray.train.torch import TorchTrainer

    output_dir.mkdir(parents=True, exist_ok=True)
    if use_gpu:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("GPU training requested but CUDA is not available")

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
        run_config=RunConfig(storage_path=str(output_dir / "ray_results"), name="tabular-cpu"),
    )
    result = trainer.fit()
    metrics = dict(result.metrics or {})
    config_path = output_dir / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    payload["ray_train"] = True
    payload["ray_metrics"] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in metrics.items() if k != "config"}
    payload["num_workers"] = num_workers
    payload["use_gpu"] = use_gpu
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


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
