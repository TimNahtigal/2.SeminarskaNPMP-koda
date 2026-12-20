"""Check the down-weighting of indirect edges on DREAM3 only, with z-scores.

    python scripts/choose_lambda.py

Prints the mean of (AUROC + AUPR) / 2 for path rules, scalings and lambdas, separately for
DREAM3 size 10 and sizes 50 + 100.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np                                            # noqa: E402

from grn import metrics as ev                                 # noqa: E402
from grn import scoring                                       # noqa: E402
from grn.data import DREAM3_KINDS, load_dream3                # noqa: E402

LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)

if __name__ == "__main__":
    for label, sizes in (("size 10", (10,)), ("sizes 50 + 100", (50, 100))):
        data = [load_dream3(f"size{s}_{k}") for s in sizes for k in DREAM3_KINDS]
        table = []
        for rule, scale, lam in itertools.product(("weakest", "product"), ("global", "column"), LAMBDAS):
            values = []
            for d in data:
                off = ~np.eye(d.n_genes, dtype=bool)
                s = scoring.downweight_indirect(scoring.z_score(d), lam, rule, scale)[off]
                hits = d.gold[off][np.argsort(-s, kind="stable")].astype(float)
                values.append((ev.auroc(hits) + ev.aupr(hits)) / 2)
            table.append((float(np.mean(values)), rule, scale, lam))
        print(f"\nDREAM3 {label}: best settings")
        for score, rule, scale, lam in sorted(table, reverse=True)[:5]:
            print(f"  {score:.4f}  rule={rule:8s} scaling={scale:7s} lambda={lam}")
        used = next(t[0] for t in table if t[1:] == ("weakest", "global", 1.0))
        print(f"  {used:.4f}  used in the paper (weakest, global, 1.0)")
