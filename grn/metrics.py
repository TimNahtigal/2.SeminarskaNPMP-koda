"""AUROC and AUPR of one ranked list, used only to choose settings on DREAM3.

The scores in the result tables come from the organisers' scripts (scripts/make_tables.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def ranked_labels(path: Path, data) -> np.ndarray:
    """1 / 0 (true edge or not) in the order of the list."""
    position = {g: i for i, g in enumerate(data.genes)}
    lines = Path(path).read_text().split("\n")
    return np.array([data.gold[position[reg], position[tar]]
                     for reg, tar, _ in (line.split("\t") for line in lines if line)], dtype=float)


def aupr(hits: np.ndarray) -> float:
    """Precision-recall area with the organisers' interpolation; hits are in rank order."""
    k = np.flatnonzero(hits) + 1                      # ranks of the true edges
    false_before = k - np.arange(1, len(k) + 1)
    step = np.ones(len(k))
    later = k > 1
    step[later] = 1.0 - false_before[later] * np.log(k[later] / (k[later] - 1))
    return float(step.sum() / len(k))


def auroc(hits: np.ndarray) -> float:
    tpr = np.cumsum(hits) / hits.sum()
    fpr = np.cumsum(1 - hits) / (len(hits) - hits.sum())
    left_of_curve = fpr[0] * tpr[0] / 2 + np.sum((fpr[1:] + fpr[:-1]) * np.diff(tpr)) / 2
    return float(1.0 - left_of_curve)
