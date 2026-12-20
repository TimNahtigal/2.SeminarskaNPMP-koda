"""Choose the hyperparameters of the ODE models on DREAM3 only. No DREAM4 file is read.

    python scripts/tune_ode.py [--out tuning_reproduced] [--jobs 8]

Every finished training is appended to <out>/results.jsonl, so an interrupted search continues
where it stopped. Selection: per model, regime combination and size, the setting with the best
mean of (AUROC + AUPR) / 2 over the DREAM3 networks and both edge scorings, written to
<out>/selected.json. Settings for DREAM4 size 10 come from DREAM3 size 10; for size 100 from
DREAM3 sizes 50 and 100 (linear) or size 50 only (kernel_svr, size 100 is very slow).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
from joblib import Parallel, delayed                          # noqa: E402

from grn import metrics as ev                                 # noqa: E402
from grn import scoring                                       # noqa: E402
from grn.data import DREAM3_KINDS, load_dream3                # noqa: E402
from grn.train import REGIME_SETS, SUBSTEPS, TrainConfig, train  # noqa: E402

SCORINGS = {"mean_abs_jacobian": scoring.mean_abs_jacobian, "knockout_response": scoring.knockout_response}
BASE = {"linear": dict(l1_w=0.005, lr=0.02, epsilon=0.01, steps=1.0),
        "kernel_svr": dict(l1_w=0.005, rkhs=0.01, width_init=1.0, lr=0.02, epsilon=0.01, steps=1.0)}
# one setting changed at a time, plus (linear only, it is cheap) two combinations
CHANGES = {
    "linear": [{}, {"l1_w": 0.001}, {"l1_w": 0.02}, {"l1_w": 0.05}, {"lr": 0.005}, {"lr": 0.05},
               {"epsilon": 0.0}, {"epsilon": 0.03}, {"steps": 0.5}, {"steps": 2.0},
               {"l1_w": 0.02, "lr": 0.05}, {"l1_w": 0.001, "steps": 2.0}],
    "kernel_svr": [{}, {"l1_w": 0.001}, {"l1_w": 0.02}, {"rkhs": 0.001}, {"rkhs": 0.1},
                   {"width_init": 0.3}, {"width_init": 3.0}, {"lr": 0.05}],
}
EXTRA_SIZE10 = {"kernel_svr": [{"lr": 0.005}, {"steps": 0.5}, {"steps": 2.0}]}


def groups(model: str) -> dict[str, list[str]]:
    large = [f"size50_{k}" for k in DREAM3_KINDS]
    if model == "linear":
        large += [f"size100_{k}" for k in DREAM3_KINDS]
    return {"10": [f"size10_{k}" for k in DREAM3_KINDS], "100": large}


def configs(model: str, group: str) -> list[dict]:
    changes = CHANGES[model] + (EXTRA_SIZE10.get(model, []) if group == "10" else [])
    return [dict(BASE[model], **c) for c in changes]


def key(model: str, hp: dict, regimes: str, network: str) -> str:
    return json.dumps([model, sorted(hp.items()), regimes, network])


def make_config(model: str, hp: dict, regimes: str) -> TrainConfig:
    """"steps" multiplies the default epochs. DREAM3 series are sampled every 10 time units
    and DREAM4's every 50, hence sample_dt 0.2 here and 1.0 on DREAM4."""
    epochs = {k: int(round(v * hp["steps"])) for k, v in (("A", 200), ("B", 100), ("C", 100))}
    return TrainConfig(model=model, regimes=regimes, l1_w=hp["l1_w"], rkhs=hp.get("rkhs"),
                       width_init=hp.get("width_init"), lr=hp["lr"], epsilon=hp["epsilon"],
                       epochs=epochs, sample_dt=0.2, substeps=SUBSTEPS[model])


def job(model_name: str, hp: dict, regimes: str, network: str) -> dict:
    torch.set_num_threads(1)
    started = time.time()
    data = load_dream3(network)
    off = ~np.eye(data.n_genes, dtype=bool)
    labels = data.gold[off]
    out = {"key": key(model_name, hp, regimes, network), "model": model_name, "hp": hp,
           "regimes": regimes, "network": network}
    try:
        model = train(data, make_config(model_name, hp, regimes))
    except RuntimeError as error:
        model, out["error"] = None, str(error)
    for name, function in SCORINGS.items():
        scores = function(model, data)[off] if model is not None else None
        if scores is None or not np.isfinite(scores).all():          # counts as a random ranking
            out[name] = {"auroc": 0.5, "aupr": float(labels.mean()), "diverged": True}
        else:
            hits = labels[np.argsort(-scores, kind="stable")].astype(float)
            out[name] = {"auroc": ev.auroc(hits), "aupr": ev.aupr(hits)}
    out["seconds"] = round(time.time() - started, 1)
    return out


def load_results(path: Path) -> dict:
    if not path.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, path.read_text().splitlines())}


def select(done: dict) -> dict:
    best = {}
    for model in BASE:
        for group, networks in groups(model).items():
            for regimes in REGIME_SETS:
                table = []
                for hp in configs(model, group):
                    rows = [done.get(key(model, hp, regimes, n)) for n in networks]
                    if all(rows):
                        score = np.mean([(r[s]["auroc"] + r[s]["aupr"]) / 2 for r in rows for s in SCORINGS])
                        table.append((float(score), hp))
                if table:
                    score, hp = max(table, key=lambda t: t[0])
                    best.setdefault(model, {}).setdefault(group, {})[regimes] = dict(
                        hp=hp, score=score, default_score=table[0][0],
                        finished=len(table), configs=len(configs(model, group)))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "tuning_reproduced")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--select-only", action="store_true", help="only rewrite selected.json")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "results.jsonl"
    done = load_results(results)
    todo = [] if args.select_only else [
        (m, hp, r, n) for m in BASE for g, nets in groups(m).items() for hp in configs(m, g)
        for r in REGIME_SETS for n in nets if key(m, hp, r, n) not in done]
    todo.sort(key=lambda t: (t[0] != "linear", int(t[3].split("_")[0][4:])))     # cheap ones first
    print(f"{len(todo)} trainings to do, {len(done)} already done", flush=True)
    started = time.time()
    with open(results, "a") as fh:
        for i, result in enumerate(Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
                delayed(job)(*t) for t in todo), 1):
            fh.write(json.dumps(result) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} after {(time.time() - started) / 60:.0f} min", flush=True)
    (args.out / "selected.json").write_text(json.dumps(select(load_results(results)), indent=1))
    print("selected settings written to", args.out / "selected.json")
