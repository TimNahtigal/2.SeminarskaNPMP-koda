"""Rank the edges of the DREAM4 networks with a statistical method (no training).

    python scripts/statistical.py --method z
    python scripts/statistical.py --method median_z --downweight

Writes <out>/<method>[_downweighted]/<network>.txt for all ten networks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grn import scoring                                       # noqa: E402
from grn.data import NETWORKS, load_dream4                    # noqa: E402
from grn.ranked_list import write_ranked_list                  # noqa: E402

METHODS = {"z": scoring.z_score, "median_z": scoring.median_z_score}


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=tuple(METHODS), required=True)
    ap.add_argument("--downweight", action="store_true", help="down-weight indirect edges")
    ap.add_argument("--lam", type=float, default=1.0, help="strength of the down-weighting")
    ap.add_argument("--out", type=Path, default=ROOT / "runs_reproduced")
    args = ap.parse_args(argv)
    run = args.out / (args.method + ("_downweighted" if args.downweight else ""))
    for names in NETWORKS.values():
        for network in names:
            data = load_dream4(network)
            scores = METHODS[args.method](data)
            matrix = (scoring.downweight_indirect(scores, args.lam) if args.downweight
                      else scoring.normalise(scores))
            write_ranked_list(matrix, data.genes, run / f"{network}.txt")
    # the command without --out, which only says where to write
    words = list(argv)
    if "--out" in words:
        del words[words.index("--out"):words.index("--out") + 2]
    (run / "config.json").write_text(json.dumps(
        {"command": "python scripts/statistical.py " + " ".join(words)}, indent=2))
    print("written", run)


if __name__ == "__main__":
    main()
