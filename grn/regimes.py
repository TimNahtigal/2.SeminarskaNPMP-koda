"""Training regimes.

A  time series: "one_step" predicts the next time point from each one,
                "all_pairs" integrates from every point to every later point of the segment
B  knockouts:   hold one gene at 0, settle, compare the other genes with the data
C  knockdowns:  the same with the gene held at its measured knockdown level

The error is |simulation - data| minus epsilon, or 0 if that is negative.
"""
from __future__ import annotations

import torch
from torch import nn

from .ode import integrate, rk4_step, settle


def epsilon_insensitive(error: torch.Tensor, epsilon: float) -> torch.Tensor:
    return (error.abs() - epsilon).clamp_min(0.0)


class TimeSeries(nn.Module):
    """Segment 1 (perturbation on) is time index 0..10, segment 2 is 10..end.

    Rollouts never cross the split. Every series gets an unknown constant offset on the basal
    production during segment 1, which is learned with the model.
    """

    def __init__(self, data, cfg):
        super().__init__()
        self.cfg = cfg
        series = torch.from_numpy(data.timeseries)
        self.register_buffer("series", series)
        n_series, n_times, n_genes = series.shape
        starts = []                                   # (series, start, end, perturbed)
        for s in range(n_series):
            for first, last, perturbed in ((0, cfg.perturbation_end, 1),
                                           (cfg.perturbation_end, n_times - 1, 0)):
                starts += [(s, a, last, perturbed) for a in range(first, last)]
        self.register_buffer("starts", torch.tensor(starts))
        self.offsets = nn.Parameter(torch.zeros(n_series, n_genes))

    def loss(self, model, generator):
        cfg = self.cfg
        rows = torch.arange(len(self.starts))
        if cfg.batch_starts < len(rows):
            rows = torch.randperm(len(rows), generator=generator)[: cfg.batch_starts]
        s, a, end, perturbed = self.starts[rows].unbind(dim=1)
        length = end - a
        if cfg.a_method == "one_step":
            length = length.clamp_max(1)
        horizon = int(length.max())
        offset = self.offsets[s] * perturbed[:, None]
        pred = integrate(lambda x: model(x, offset=offset), self.series[s, a],
                         horizon, cfg.sample_dt, cfg.substeps)[1:]
        steps = torch.arange(1, horizon + 1)[:, None]
        times = torch.minimum(a[None, :] + steps, end[None, :])
        target = self.series[s[None, :], times]
        mask = (steps <= length[None, :]).to(pred.dtype)[:, :, None]
        error = epsilon_insensitive(pred - target, cfg.epsilon) * mask
        fit = error.sum() / (mask.sum() * model.n_genes)
        return fit + cfg.l1_offset * self.offsets.abs().mean(), fit


class SteadyState(nn.Module):
    """One row per perturbed gene, held at `values` and left out of the error.

    A last row is the unperturbed wildtype, which must stay where it is.
    """

    def __init__(self, data, cfg, observed, values):
        super().__init__()
        self.cfg = cfg
        n = data.n_genes
        wildtype = torch.from_numpy(data.wildtype)
        x0 = wildtype.repeat(n, 1)
        free = torch.ones(n, n)
        free.fill_diagonal_(0.0)
        x0.diagonal().copy_(values)
        self.register_buffer("x0", torch.cat([x0, wildtype[None]]))
        self.register_buffer("free", torch.cat([free, torch.ones(1, n)]))
        self.register_buffer("target", torch.cat([torch.from_numpy(observed), wildtype[None]]))

    def loss(self, model, generator):
        cfg = self.cfg
        h = cfg.sample_dt / cfg.substeps

        def f(x):
            return model(x) * self.free

        # Settle without gradients, then backpropagate through the last few steps only
        # (truncated backpropagation, a good approximation at a fixed point).
        x, settled = settle(f, self.x0, h, cfg.settle_max_steps, cfg.settle_tol)
        for _ in range(cfg.grad_steps):
            x = rk4_step(f, x, h)
        keep = settled.to(x.dtype)[:, None] * self.free      # unsettled rows are ignored
        error = epsilon_insensitive(x - self.target, cfg.epsilon) * keep
        fit = error.sum() / keep.sum().clamp_min(1.0)
        return fit, fit


def build_regime(name: str, data, cfg) -> nn.Module:
    if name == "A":
        return TimeSeries(data, cfg)
    if name == "B":
        return SteadyState(data, cfg, data.knockouts, torch.zeros(data.n_genes))
    if name == "C":
        return SteadyState(data, cfg, data.knockdowns,
                           torch.from_numpy(data.knockdowns.diagonal().copy()))
    raise ValueError(f"unknown regime {name!r}")
