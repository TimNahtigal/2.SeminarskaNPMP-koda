"""Edge scores, as (n, n) arrays [regulator j, target i] >= 0.

Model based: mean_abs_jacobian, knockout_response. Statistical (no model): z_score,
median_z_score, and downweight_indirect on top of either of them.
"""
from __future__ import annotations

import numpy as np
import torch

from .models import LinearRegression
from .ode import settle


def mean_abs_jacobian(model, data) -> np.ndarray:
    """Mean |d f_i / d x_j| over all observed training states."""
    if isinstance(model, LinearRegression):          # constant: exactly |W| (no self edges)
        return model.weights().abs().T.detach().numpy()
    states = torch.from_numpy(data.observed_states())
    jacobian = torch.func.jacrev(lambda x: model(x[None])[0])
    total = torch.zeros(model.n_genes, model.n_genes)
    for chunk in states.split(16):
        total += torch.func.vmap(jacobian)(chunk).abs().sum(dim=0)   # [target, regulator]
    return (total / len(states)).T.detach().numpy()


def knockout_response(model, data) -> np.ndarray:
    """|change of the steady state of gene i when gene j is knocked out in the learned model|.
    A diverging simulation gives non-finite values."""
    n = model.n_genes
    wildtype = torch.from_numpy(data.wildtype)
    free = torch.ones(n, n)
    free.fill_diagonal_(0.0)
    with torch.no_grad():
        baseline, _ = settle(model, wildtype[None], max_steps=400, tol=1e-4)
        knocked, _ = settle(lambda x: model(x) * free, wildtype.repeat(n, 1) * free,
                            max_steps=400, tol=1e-4)
    return (knocked - baseline).abs().numpy()


def z_score(data) -> np.ndarray:
    """|knockout value - mean| / standard deviation of each gene over all knockouts."""
    ko = data.knockouts
    return np.abs(ko - ko.mean(axis=0)) / (ko.std(axis=0) + 1e-8)


def median_z_score(data) -> np.ndarray:
    """|knockout value - median| / standard deviation (Greenfield et al. 2010), both computed
    from the wildtype, the first point of every time series and all knockouts."""
    pool = np.concatenate([data.wildtype[None], data.timeseries[:, 0, :], data.knockouts])
    return np.abs(data.knockouts - np.median(pool, axis=0)) / (pool.std(axis=0) + 1e-8)


def normalise(scores: np.ndarray) -> np.ndarray:
    """Scaled to [0, 1], no self loops."""
    matrix = np.array(scores, dtype=float)
    np.fill_diagonal(matrix, 0.0)
    top = matrix.max()
    return matrix / top if top > 0 else matrix


def downweight_indirect(scores: np.ndarray, lam: float = 1.0, rule: str = "weakest",
                        scaling: str = "global") -> np.ndarray:
    """Lower the edges a -> c that a two step path a -> b -> c could explain.

    result = w(a, c) * (1 - lam * max over b of path(a, b, c))
    rule "weakest": path = min(w(a, b), w(b, c)); "product": w(a, b) * w(b, c)
    scaling of w used for the paths: by the largest score ("global") or by the largest
    score of each target ("column"). The defaults are the settings used in the paper.
    """
    x = np.array(scores, dtype=float)
    np.fill_diagonal(x, 0.0)
    x = x / x.max() if x.max() > 0 else x
    if scaling == "global":
        w = x / (x.max() + 1e-12)
    elif scaling == "column":
        w = x / (x.max(axis=0, keepdims=True) + 1e-12)
    else:
        raise ValueError(f"unknown scaling {scaling!r}")
    ab, bc = w[:, :, None], w[None, :, :]
    path = {"weakest": np.minimum, "product": np.multiply}[rule](ab, bc).max(axis=1)
    return x * (1.0 - lam * path)


def replace_non_finite(scores: np.ndarray) -> np.ndarray:
    """Edges without a finite score carry no information: give them tiny random scores (fixed
    seed). Zeros would rank them in gene number order, which scores above chance."""
    bad = ~np.isfinite(scores)
    if not bad.any():
        return scores
    noise = np.random.default_rng(0).random(scores.shape) * 1e-3
    top = np.nanmax(np.where(bad, 0.0, scores))
    return np.where(bad, noise * (top or 1.0) * 1e-3, scores)
