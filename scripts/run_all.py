"""Run every experiment of the paper again, with the commands stored in runs/*/config.json.

    python scripts/run_all.py [--out runs_reproduced] [--jobs 5]
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "runs_reproduced"))
    ap.add_argument("--jobs", default="5")
    args = ap.parse_args()
    # statistical methods first (seconds), then the small models, then the large ones
    configs = sorted((ROOT / "runs").glob("*/config.json"),
                     key=lambda p: (p.parent.name.endswith("size100"), "size" in p.parent.name,
                                    p.parent.name.startswith("kernel"), p.parent.name))
    for config in configs:
        words = shlex.split(json.loads(config.read_text())["command"])[1:]     # without "python"
        extra = ["--out", args.out] + (["--jobs", args.jobs] if words[0].endswith("train.py") else [])
        print(">", " ".join(words), flush=True)
        subprocess.run([sys.executable, *words, *extra], cwd=ROOT, check=True)
