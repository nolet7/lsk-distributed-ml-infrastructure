"""PyTorch tabular classifier used by CPU training and inference."""

from __future__ import annotations

import torch
from torch import nn


class TabularMLP(nn.Module):
    def __init__(self, n_features: int = 8, hidden: int = 32, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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
