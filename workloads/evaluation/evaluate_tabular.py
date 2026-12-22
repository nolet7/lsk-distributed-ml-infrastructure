#!/usr/bin/env python3
"""Evaluate a safely serialized tabular PyTorch model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from workloads.inference.tabular_engine import TabularEngine
from workloads.training.model import FEATURE_COLUMNS, LABEL_COLUMN


def evaluate(model_dir: Path, csv_path: Path, output_path: Path | None = None) -> dict:
    engine = TabularEngine(model_dir)
    frame = pd.read_csv(csv_path)
    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    labels = frame[LABEL_COLUMN].to_numpy(dtype=np.int64)
    split_seed = int(engine.config.get("split_seed", 7))
    test_size = float(engine.config.get("split_test_size", 0.2))
    # Reuse the training holdout so promotion metrics never score training rows.
    _, features, _, labels = train_test_split(
        features, labels, test_size=test_size, random_state=split_seed, stratify=labels
    )
    probs = []
    preds = []
    for row in features:
        result = engine.predict_row(row.tolist())
        probs.append(result["probability"])
        preds.append(result["prediction"])
    y_prob = np.array(probs)
    y_pred = np.array(preds)
    metrics = {
        "accuracy": float(accuracy_score(labels, y_pred)),
        "f1": float(f1_score(labels, y_pred, zero_division=0)),
        "precision": float(precision_score(labels, y_pred, zero_division=0)),
        "recall": float(recall_score(labels, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(labels, y_prob)) if len(set(labels.tolist())) > 1 else 0.0,
        "n_rows": int(len(labels)),
        "device": "cpu",
        "engine": "pytorch-tabular",
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    metrics = evaluate(Path(args.model_dir), Path(args.data), Path(args.output) if args.output else None)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
