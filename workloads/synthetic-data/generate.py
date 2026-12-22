#!/usr/bin/env python3
"""Generate versioned synthetic enterprise tabular data for CPU-only training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_spend",
    "support_tickets",
    "late_payments",
    "product_count",
    "engagement_score",
    "region_risk",
    "contract_value",
]
LABEL_COLUMN = "defaulted"


def generate_frame(n_rows: int = 2000, seed: int = 7, drift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, size=n_rows)
    spend = rng.normal(120 if not drift else 180, 35, size=n_rows).clip(10, 500)
    tickets = rng.poisson(1.4 if not drift else 3.2, size=n_rows)
    late = rng.poisson(0.4 if not drift else 1.1, size=n_rows)
    products = rng.integers(1, 6, size=n_rows)
    engagement = rng.uniform(0, 1, size=n_rows)
    region_risk = rng.uniform(0, 1, size=n_rows)
    contract = rng.normal(2400, 600, size=n_rows).clip(200, 8000)

    logits = (
        -0.15
        + 0.02 * (36 - tenure)
        + 0.006 * (spend - 120)
        + 0.35 * tickets
        + 0.55 * late
        - 0.22 * products
        - 1.4 * engagement
        + 1.1 * region_risk
        + 0.0002 * contract
    )
    probs = 1 / (1 + np.exp(-logits))
    labels = (rng.uniform(0, 1, size=n_rows) < probs).astype(int)

    frame = pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_spend": spend.round(2),
            "support_tickets": tickets,
            "late_payments": late,
            "product_count": products,
            "engagement_score": engagement.round(4),
            "region_risk": region_risk.round(4),
            "contract_value": contract.round(2),
            LABEL_COLUMN: labels,
        }
    )
    return frame


def write_dataset(output_dir: Path, n_rows: int, seed: int, version: str, drift: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = generate_frame(n_rows=n_rows, seed=seed, drift=drift)
    csv_path = output_dir / "data.csv"
    frame.to_csv(csv_path, index=False)
    checksum = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    schema = {
        "features": FEATURE_COLUMNS,
        "label": LABEL_COLUMN,
        "n_rows": int(len(frame)),
        "positive_rate": float(frame[LABEL_COLUMN].mean()),
        "version": version,
        "seed": seed,
        "drift": drift,
        "license": "CC0-synthetic",
        "checksum_sha256": checksum,
    }
    (output_dir / "schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    (output_dir / "VERSION").write_text(version + "\n", encoding="utf-8")
    return schema


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=".lsk-data/datasets/enterprise-risk/v1")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--drift", action="store_true")
    args = parser.parse_args()
    schema = write_dataset(Path(args.output), args.rows, args.seed, args.version, args.drift)
    print(json.dumps(schema, indent=2))


if __name__ == "__main__":
    main()
