"""Loading of the DREAM4 and DREAM3 in-silico networks (see README.md for the folder layout).

Matrices are always indexed [regulator, target]; in the data tables row k is the steady state
with gene k perturbed.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DREAM3_DIR, DREAM4_DIR

SIZES = (10, 100)                                            # DREAM4 sub-challenges used
NETWORKS = {size: [f"size{size}_{i}" for i in range(1, 6)] for size in SIZES}
DREAM3_KINDS = ("Ecoli1", "Ecoli2", "Yeast1", "Yeast2", "Yeast3")


@dataclass
class NetworkData:
    name: str
    genes: list[str]
    wildtype: np.ndarray            # (n,)
    knockouts: np.ndarray           # (n, n)
    knockdowns: np.ndarray          # (n, n)
    timeseries: np.ndarray          # (series, time, n)
    multifactorial: np.ndarray | None
    gold: np.ndarray                # (n, n), gold[regulator, target] in {0, 1}; only for evaluation

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    def observed_states(self) -> np.ndarray:
        """All training expression vectors (no gold standard information)."""
        parts = [self.wildtype[None], self.knockouts, self.knockdowns,
                 self.timeseries.reshape(-1, self.n_genes)]
        if self.multifactorial is not None:
            parts.append(self.multifactorial)
        return np.concatenate(parts).astype(np.float32)


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def _read_timeseries(path: Path) -> np.ndarray:
    """Series are separated by blank lines under one shared header; the first column is time."""
    header, _, body = path.read_text().replace("\r\n", "\n").partition("\n")
    blocks = [b for b in body.split("\n\n") if b.strip()]
    frames = [pd.read_csv(io.StringIO(header + "\n" + b.strip()), sep="\t") for b in blocks]
    return np.stack([f.iloc[:, 1:].to_numpy(np.float32) for f in frames])


def _gold_matrix(edges: pd.DataFrame, genes: list[str]) -> np.ndarray:
    position = {g: i for i, g in enumerate(genes)}
    gold = np.zeros((len(genes), len(genes)), dtype=np.int8)
    gold[edges.reg.map(position).to_numpy(), edges.tar.map(position).to_numpy()] = edges.edge
    return gold


def load_dream4(name: str) -> NetworkData:
    """name: "size10_1" ... "size100_5"."""
    size_str, index = name.split("_")
    size = int(size_str.removeprefix("size"))
    prefix = f"insilico_size{size}_{index}"
    folder = DREAM4_DIR / f"DREAM4_InSilico_Size{size}" / prefix

    def table(kind: str) -> np.ndarray:
        return _read_table(folder / f"{prefix}_{kind}.tsv").to_numpy(np.float32)

    genes = list(_read_table(folder / f"{prefix}_wildtype.tsv").columns)
    multifactorial = folder / f"{prefix}_multifactorial.tsv"
    gold_file = (DREAM4_DIR / "DREAM4_InSilicoNetworks_GoldStandard" / "DREAM4_Challenge2_GoldStandards"
                 / f"Size {size}" / f"DREAM4_GoldStandard_InSilico_Size{size}_{index}.tsv")
    edges = pd.read_csv(gold_file, sep="\t", header=None, names=["reg", "tar", "edge"])
    return NetworkData(
        name=name, genes=genes,
        wildtype=table("wildtype")[0],
        knockouts=table("knockouts"),
        knockdowns=table("knockdowns"),
        timeseries=_read_timeseries(folder / f"{prefix}_timeseries.tsv"),
        multifactorial=table("multifactorial") if multifactorial.exists() else None,
        gold=_gold_matrix(edges, genes))


def load_dream3(name: str) -> NetworkData:
    """name: "size10_Ecoli1" ... "size100_Yeast3". Used only to choose settings."""
    size_str, kind = name.split("_")
    size = int(size_str.removeprefix("size"))
    data_dir = DREAM3_DIR / f"Size{size}" / "DREAM3 data"
    stem = f"InSilicoSize{size}-{kind}"
    genes = [c for c in _read_table(data_dir / f"{stem}-null-mutants.tsv").columns if c != "strain"]

    def perturbations(suffix: str) -> tuple[np.ndarray, np.ndarray]:
        """(wildtype, one row per gene in gene order); rows are named like G3(-/-)."""
        table = _read_table(data_dir / f"{stem}-{suffix}.tsv").set_index("strain")
        rows = {label.split("(")[0]: values for label, values in
                zip(table.index, table.to_numpy(np.float32)) if label != "wt"}
        return table.loc["wt"].to_numpy(np.float32), np.stack([rows[g] for g in genes])

    wildtype, knockouts = perturbations("null-mutants")
    edges = pd.read_csv(DREAM3_DIR / f"Size{size}" / "DREAM3 gold standards"
                        / f"DREAM3GoldStandard_InSilicoSize{size}_{kind}.txt",
                        sep=r"\s+", header=None, names=["reg", "tar", "edge"])
    return NetworkData(
        name=f"dream3_{name}", genes=genes, wildtype=wildtype, knockouts=knockouts,
        knockdowns=perturbations("heterozygous")[1],
        timeseries=_read_timeseries(data_dir / f"{stem}-trajectories.tsv"),
        multifactorial=None, gold=_gold_matrix(edges, genes))
