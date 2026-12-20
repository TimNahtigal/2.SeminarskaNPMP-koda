"""Train one model on the five DREAM4 networks of one size and score every possible edge.

Example:
    python scripts/train.py --model linear --regimes one_step --size 10 --l1 0.001 --epochs 400 200 200

Writes <out>/<model>_<regimes>_size<size>/ with config.json and, per network, model.pt,
train.log, status.json and two ranked edge lists (jacobian.txt, knockout.txt).
Finished networks are not trained again.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
from joblib import Parallel, delayed                          # noqa: E402

from grn import scoring                                       # noqa: E402
from grn.data import NETWORKS, load_dream4                    # noqa: E402
from grn.ranked_list import write_ranked_list                  # noqa: E402
from grn.train import REGIME_SETS, SUBSTEPS, TrainConfig, train  # noqa: E402


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("linear", "kernel_svr"), required=True)
    ap.add_argument("--regimes", choices=tuple(REGIME_SETS), required=True)
    ap.add_argument("--size", type=int, choices=(10, 100), required=True)
    ap.add_argument("--l1", type=float, required=True, help="L1 penalty on the weights")
    ap.add_argument("--rkhs", type=float, help="kernel_svr: smoothness penalty")
    ap.add_argument("--width", type=float, help="kernel_svr: initial kernel width")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--epsilon", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, nargs=3, default=(200, 100, 100), metavar=("A", "B", "C"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=5, help="networks trained in parallel")
    ap.add_argument("--out", type=Path, default=ROOT / "runs_reproduced")
    return ap


def config_from_args(args) -> TrainConfig:
    if args.model == "kernel_svr" and (args.rkhs is None or args.width is None):
        raise SystemExit("kernel_svr needs --rkhs and --width")
    return TrainConfig(model=args.model, regimes=args.regimes, l1_w=args.l1, rkhs=args.rkhs,
                       width_init=args.width, lr=args.lr, epsilon=args.epsilon,
                       epochs=dict(zip("ABC", args.epochs)), substeps=SUBSTEPS[args.model],
                       seed=args.seed)


def train_network(cfg: TrainConfig, network: str, folder: Path) -> str:
    torch.set_num_threads(1)                  # results depend on the number of threads
    folder.mkdir(parents=True, exist_ok=True)
    data = load_dream4(network)
    with open(folder / "train.log", "w") as fh:
        model = train(data, cfg, log=lambda line: print(line, file=fh, flush=True))
    jacobian = scoring.mean_abs_jacobian(model, data)
    write_ranked_list(scoring.normalise(jacobian), data.genes, folder / "jacobian.txt")
    torch.set_num_threads(4)                  # the thread count used for the knockout scores of the paper
    response = scoring.knockout_response(model, data)
    write_ranked_list(scoring.normalise(scoring.replace_non_finite(response)), data.genes,
                      folder / "knockout.txt")
    (folder / "status.json").write_text(json.dumps(
        {"non_finite_knockout_scores": int((~np.isfinite(response)).sum()), "scores": response.size}))
    torch.save(model.saved_state(), folder / "model.pt")      # written last: marks "finished"
    return network


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    args = parser().parse_args(argv)
    cfg = config_from_args(args)
    run = args.out / f"{cfg.model}_{cfg.regimes}_size{args.size}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(
        {"command": "python scripts/train.py " + " ".join(argv), "config": asdict(cfg)}, indent=2))
    pending = [n for n in NETWORKS[args.size] if not (run / n / "model.pt").exists()]
    print(f"{run.name}: training {len(pending)} of 5 networks", flush=True)
    for network in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(train_network)(cfg, n, run / n) for n in pending):
        print(f"  {network} done", flush=True)


if __name__ == "__main__":
    main()
