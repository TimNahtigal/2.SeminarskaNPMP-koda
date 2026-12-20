"""Both result tables of the paper, scored with the organisers' own MATLAB scripts in GNU Octave.

    python scripts/make_tables.py --octave /path/to/octave-cli [--runs runs]

Copies the organisers' matlab/ folder, gold standards and probability densities from
data/DREAM4/DREAM4_Challenge2_Script to a temporary folder (the originals are not modified),
puts the ranked lists of each experiment into INPUT/my_predictions and calls batch_evaluation.m
unchanged. Places need the leaderboard (see README.md); without it they are left out.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grn.data import NETWORKS                                  # noqa: E402
from grn.paths import DATA_DIR, DREAM4_DIR                                # noqa: E402

MODELS = {"kernel_svr": "SVR", "linear": "LR"}
REGIMES = {"all_pairs": "A+B+C, vse poti", "one_step": "A+B+C, skrajšane", "BC": "B+C"}
SCORINGS = {"jacobian": "Jakobi", "knockout": "izločitev"}
STATISTICAL = {"z": "z-vrednosti", "z_downweighted": "z-vrednosti z dušenjem",
               "median_z": "medianske z-vrednosti", "median_z_downweighted": "medianske z-vrednosti z dušenjem"}


def load_leaderboard(path: Path) -> dict[int, list[float]]:
    if not path.exists():
        return {}
    board: dict[int, list[float]] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            board.setdefault(int(row["size"]), []).append(float(row["overall_score"]))
    return board


def score_with_organisers(octave: str, jobs: dict) -> dict:
    """jobs: {(label, size): {network: ranked list}}. Returns {(label, size): result}."""
    official = DREAM4_DIR / "DREAM4_Challenge2_Script"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copytree(official / "matlab", stage / "matlab")
        for sub in ("gold_standards", "probability_densities"):
            shutil.copytree(official / "INPUT" / sub, stage / "INPUT" / sub)
        lines = ["% calls the organisers' batch_evaluation.m unchanged"]
        for (label, size), paths in jobs.items():
            target = stage / "predictions" / label / str(size)
            target.mkdir(parents=True)
            for network, path in paths.items():         # names sort 1..5 and are paired with pdf 1..5
                index = network.split("_")[1]
                shutil.copyfile(path, target / f"DREAM4_Prediction_InSilico_Size{size}_{index}.txt")
            dest = f"../INPUT/my_predictions/{size}"
            lines += [f"if exist('{dest}', 'dir'), rmdir('{dest}', 's'); end", f"mkdir('{dest}');",
                      f"copyfile('../predictions/{label}/{size}/*', '{dest}');",
                      f"[AUROC,AUPR,~,~,~,~,~,~,SCORE] = batch_evaluation({1 if size == 10 else 2});",
                      f"printf('RESULT\\t{label}\\t{size}\\t%.10f\\t%.10f\\t%.10f\\n', "
                      "SCORE, mean(AUROC), mean(AUPR));"]
        (stage / "matlab" / "run_experiments.m").write_text("\n".join(lines) + "\n")
        proc = subprocess.run([octave, "--no-gui", "--eval", "run_experiments"],
                              cwd=stage / "matlab", capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(f"Octave failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}")
    results = {}
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT\t"):
            _, label, size, score, auroc, aupr = line.split("\t")
            results[label, int(size)] = {"score": float(score), "auroc": float(auroc), "aupr": float(aupr)}
    if results.keys() != jobs.keys():
        raise SystemExit(f"Octave returned {len(results)} of {len(jobs)} results:\n{proc.stdout[-3000:]}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--octave", required=True, help="octave-cli executable")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--leaderboard", type=Path, default=DATA_DIR / "leaderboard.csv")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    board = load_leaderboard(args.leaderboard)

    def diverged(folders: list[Path]) -> bool:
        """No finite knockout response on any network."""
        files = [f / "status.json" for f in folders]
        if not all(f.exists() for f in files):
            return False
        status = [json.loads(f.read_text()) for f in files]
        return all(s["non_finite_knockout_scores"] == s["scores"] for s in status)

    # every table cell that has its five ranked lists is scored in one Octave session
    jobs: dict = {}

    def add(label: str, size: int, paths: dict) -> None:
        if all(p.exists() for p in paths.values()):
            jobs[label, size] = paths

    for size, names in NETWORKS.items():
        for model in MODELS:
            for regimes in REGIMES:
                run = args.runs / f"{model}_{regimes}_size{size}"
                for scoring in SCORINGS:
                    if not (scoring == "knockout" and diverged([run / n for n in names])):
                        add(f"{model}_{regimes}_{scoring}", size, {n: run / n / f"{scoring}.txt" for n in names})
        for folder in STATISTICAL:
            add(folder, size, {n: args.runs / folder / f"{n}.txt" for n in names})
    if not jobs:
        raise SystemExit(f"no ranked lists found in {args.runs}")
    results = score_with_organisers(args.octave, jobs)

    def cell(label: str, size: int) -> str:
        if (label, size) not in results:
            return "- | - | -"
        r = results[label, size]
        shown = round(r["score"], 2)
        place = f" ({1 + sum(v > shown for v in board[size])})" if size in board else ""
        return f"{r['score']:.2f}{place} | {r['auroc']:.3f} | {r['aupr']:.3f}"

    head = "| size 10: score (place) | AUROC | AUPR | size 100: score (place) | AUROC | AUPR |"
    print("## ODE models\n\n| model | regimes | scoring " + head + "\n|" + "---|" * 9)
    for model, model_name in MODELS.items():
        for regimes, regime_name in REGIMES.items():
            for scoring, scoring_name in SCORINGS.items():
                cells = []
                for size, names in NETWORKS.items():
                    run = args.runs / f"{model}_{regimes}_size{size}"
                    if scoring == "knockout" and diverged([run / n for n in names]):
                        cells.append("diverged | - | -")
                    else:
                        cells.append(cell(f"{model}_{regimes}_{scoring}", size))
                print(f"| {model_name} | {regime_name} | {scoring_name} | " + " | ".join(cells) + " |")

    print("\n## Statistical methods\n\n| method " + head + "\n|" + "---|" * 7)
    for folder, name in STATISTICAL.items():
        print(f"| {name} | " + " | ".join(cell(folder, size) for size in NETWORKS) + " |")
