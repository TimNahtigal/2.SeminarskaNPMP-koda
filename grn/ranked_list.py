"""Ranked edge lists in the DREAM4 submission format."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def write_ranked_list(matrix: np.ndarray, genes: list[str], path: Path) -> None:
    """regulator, target, confidence; best first. All possible edges except self loops."""
    n = len(genes)
    edges = [(matrix[j, i], genes[j], genes[i]) for j in range(n) for i in range(n) if i != j]
    edges.sort(key=lambda e: -e[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{reg}\t{tar}\t{score:.6f}\n" for score, reg, tar in edges))
