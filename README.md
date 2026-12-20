# Gene regulatory network inference on DREAM4

Code and results for the two result tables of the paper "DREAM4 izziv": ODE models (linear regression and
a differentiable kernel SVR) and z-score methods on the DREAM4 in-silico Size10 and Size100 sub-challenges.

## 1. Data you need to provide

The DREAM data and the organisers' scoring scripts are **not** included. Put them in `data/` (or set the
environment variable `GRN_DATA` to a folder with the same layout):

```
data/
├── DREAM4/
│   ├── DREAM4_InSilico_Size10/insilico_size10_1 ... _5/
│   │       insilico_size10_1_{wildtype,knockouts,knockdowns,timeseries,multifactorial}.tsv
│   ├── DREAM4_InSilico_Size100/insilico_size100_1 ... _5/
│   │       insilico_size100_1_{wildtype,knockouts,knockdowns,timeseries}.tsv
│   ├── DREAM4_InSilicoNetworks_GoldStandard/DREAM4_Challenge2_GoldStandards/
│   │       Size 10/DREAM4_GoldStandard_InSilico_Size10_1.tsv ...
│   │       Size 100/DREAM4_GoldStandard_InSilico_Size100_1.tsv ...
│   └── DREAM4_Challenge2_Script/            the organisers' scoring scripts, for the result tables
│           matlab/
│           INPUT/gold_standards/
│           INPUT/probability_densities/     pdf_size10_1.mat ... pdf_size100_5.mat
├── DREAM3/                                  only for choosing settings
│   └── Size10/, Size50/, Size100/, each with
│           DREAM3 data/InSilicoSize10-Ecoli1-{null-mutants,heterozygous,trajectories}.tsv ...
│           DREAM3 gold standards/DREAM3GoldStandard_InSilicoSize10_Ecoli1.txt ...
└── leaderboard.csv                          only for the places in the tables
```

The DREAM4 and DREAM3 files come from the DREAM challenge pages on Synapse (<https://www.synapse.org>,
DREAM4 is project `syn3049712`).

`leaderboard.csv` holds the final leaderboard of the two sub-challenges, one row per team (29 for size 10,
19 for size 100), typed or exported from the leaderboard on Synapse:

```
size,team,overall_score
10,amalia,7.127
10,...,...
100,ALF,71.589
```

The "winning team" rows of the paper are copied from that leaderboard; nothing here computes them.

## 2. Installation

Python 3.12, CPU only.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

The result tables also need GNU Octave (9.4 was used), which runs the organisers' scoring scripts.

## 3. Running the experiments

Everything at once (about 1.5 to 2 hours on 8 cores, almost all of it the kernel SVR on 100 genes):

```
python scripts/run_all.py                 # trains into runs_reproduced/
python scripts/check_reproduction.py      # compares with runs/, expects all lists identical
python scripts/make_tables.py --octave <path to octave-cli> --runs runs_reproduced
```

To see only the tables from the results already in `runs/`, run
`python scripts/make_tables.py --octave <path to octave-cli>`.
An interrupted run can simply be started again: finished networks are skipped.

### ODE models (table of ODE results)

Each command trains the five networks of one size and scores the edges in both ways:
`jacobian.txt` ("Jakobi") and `knockout.txt` ("izločitev").

| regimes argument | in the paper |
|---|---|
| `all_pairs` | A+B+C, vse poti |
| `one_step` | A+B+C, skrajšane |
| `BC` | B+C |

Linear regression (LR):

```
python scripts/train.py --model linear --regimes all_pairs --size 10  --l1 0.001 --epochs 400 200 200
python scripts/train.py --model linear --regimes one_step  --size 10  --l1 0.001 --epochs 400 200 200
python scripts/train.py --model linear --regimes BC        --size 10  --l1 0.001 --epochs 200 100 100
python scripts/train.py --model linear --regimes all_pairs --size 100 --l1 0.001 --epochs 200 100 100
python scripts/train.py --model linear --regimes one_step  --size 100 --l1 0.05  --epochs 200 100 100
python scripts/train.py --model linear --regimes BC        --size 100 --l1 0.001 --epochs 400 200 200
```

Kernel SVR:

```
python scripts/train.py --model kernel_svr --regimes all_pairs --size 10  --l1 0.005 --rkhs 0.01 --width 1.0 --lr 0.005
python scripts/train.py --model kernel_svr --regimes one_step  --size 10  --l1 0.005 --rkhs 0.01 --width 1.0 --lr 0.005
python scripts/train.py --model kernel_svr --regimes BC        --size 10  --l1 0.005 --rkhs 0.01 --width 1.0 --lr 0.005
python scripts/train.py --model kernel_svr --regimes all_pairs --size 100 --l1 0.005 --rkhs 0.01 --width 3.0 --lr 0.02
python scripts/train.py --model kernel_svr --regimes one_step  --size 100 --l1 0.005 --rkhs 0.01 --width 3.0 --lr 0.02
python scripts/train.py --model kernel_svr --regimes BC        --size 100 --l1 0.005 --rkhs 0.01 --width 3.0 --lr 0.02
```

Defaults: `--lr 0.02 --epsilon 0.01 --epochs 200 100 100 --seed 0`. The full command and every setting of each
run are in `runs/<run>/config.json`.

"Divergiral" in the paper (LR, size 100, izločitev, `all_pairs` and `BC`) means that the simulation of the
trained model gave no finite value on any of the five networks. Their `knockout.txt` is a random order.

### Statistical methods (table of statistical results)

```
python scripts/statistical.py --method z                          # z-vrednosti
python scripts/statistical.py --method z --downweight             # z-vrednosti z dušenjem
python scripts/statistical.py --method median_z                   # medianske z-vrednosti
python scripts/statistical.py --method median_z --downweight      # medianske z-vrednosti z dušenjem
```

### Choosing the settings on DREAM3

```
python scripts/tune_ode.py                            # full search, 825 trainings, about 4 hours on 8 cores
python scripts/tune_ode.py --select-only --out tuning # choose again from the included results
python scripts/choose_lambda.py                       # down-weighting of indirect edges
```

`tuning/` holds the results of the search used for the paper.

### Scoring

`make_tables.py` runs the organisers' `batch_evaluation.m` unchanged on the ranked lists, so all DREAM4 scores,
AUROC and AUPR in the tables come from their code. This repository contains no DREAM4 scoring code. The DREAM3
setting search computes AUROC and AUPR itself (`grn/metrics.py`).

## 4. Reproducibility

With the versions in `requirements.txt`, the ranked lists in `runs/` were reproduced exactly on the machine used
for the paper (Windows 11, 8 cores, CPU). Floating point results depend on the number of threads, so it is fixed in
`scripts/train.py`: one thread for training and the Jacobian, four for the knockout response, as for the paper. On
other processors, operating systems or library versions the last digits of the scores can differ.

## 5. Layout

```
grn/          data loading, the two ODE models, training regimes, edge scores, ranked lists
scripts/      the experiments (see above)
runs/         settings, ranked edge lists and trained models of the paper
tuning/       DREAM3 search results
tests/        a few checks
```

A saved model (`model.pt`) holds only learned parameters. The SVR centres are training data points and are not
stored; `grn.train.build_model` recreates them from the data with the same seed before the parameters are loaded.
