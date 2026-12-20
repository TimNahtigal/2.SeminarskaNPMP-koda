"""Compare the ranked edge lists of a new run with the ones of the paper.

    python scripts/check_reproduction.py [--runs runs_reproduced]
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs_reproduced")
    args = ap.parse_args()
    reference = sorted((ROOT / "runs").rglob("*.txt"))
    missing, different = [], []
    for path in reference:
        relative = path.relative_to(ROOT / "runs")
        other = args.runs / relative
        if not other.exists():
            missing.append(relative)
        elif other.read_text() != path.read_text():
            different.append(relative)
    print(f"{len(reference)} ranked lists: {len(reference) - len(missing) - len(different)} identical, "
          f"{len(different)} different, {len(missing)} missing")
    for path in different[:20]:
        print("  different:", path)
    raise SystemExit(1 if different or missing else 0)
