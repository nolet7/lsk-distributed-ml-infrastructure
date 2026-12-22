"""Drift and data-quality metrics. Alerts never auto-retrain or auto-promote."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy import stats


def psi(expected: Iterable[float], actual: Iterable[float], buckets: int = 10) -> float:
    expected_arr = np.asarray(list(expected), dtype=float)
    actual_arr = np.asarray(list(actual), dtype=float)
    if expected_arr.size == 0 or actual_arr.size == 0:
        return 0.0
    quantiles = np.linspace(0, 100, buckets + 1)
    cuts = np.unique(np.percentile(expected_arr, quantiles))
    if cuts.size < 2:
        return 0.0
    e_counts, _ = np.histogram(expected_arr, bins=cuts)
    a_counts, _ = np.histogram(actual_arr, bins=cuts)
    e_perc = np.clip(e_counts / max(e_counts.sum(), 1), 1e-6, None)
    a_perc = np.clip(a_counts / max(a_counts.sum(), 1), 1e-6, None)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))


def ks_statistic(expected: Iterable[float], actual: Iterable[float]) -> float:
    expected_arr = np.asarray(list(expected), dtype=float)
    actual_arr = np.asarray(list(actual), dtype=float)
    if expected_arr.size == 0 or actual_arr.size == 0:
        return 0.0
    result = stats.ks_2samp(expected_arr, actual_arr)
    return float(result.statistic)


def missing_rate(rows: list[dict], features: list[str]) -> float:
    if not rows:
        return 0.0
    missing = 0
    total = len(rows) * len(features)
    for row in rows:
        for feature in features:
            if feature not in row or row[feature] is None or (isinstance(row[feature], float) and math.isnan(row[feature])):
                missing += 1
    return missing / max(total, 1)
