"""The two ODE models. Both describe

    dx/dt = decay * (production(x) * scale + offset - x),    decay = 1

  production(x)  what is learned (the level each gene is driven to)
  scale          per gene multiplier (1 = unperturbed)
  offset         external change of basal production (time-series perturbation)

No gene regulates itself.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class GRNModel(nn.Module):
    data_buffers: tuple[str, ...] = ()      # buffers copied from the training data, never saved

    def __init__(self, n_genes: int):
        super().__init__()
        self.n_genes = n_genes
        mask = torch.ones(n_genes, n_genes)
        mask.fill_diagonal_(0.0)
        self.register_buffer("input_mask", mask)            # [target, regulator]

    def init_from_data(self, data, generator: torch.Generator) -> None:
        """Initialise from the training data (never from the gold standard)."""

    def production(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decay(self) -> torch.Tensor:
        return torch.ones(self.n_genes)

    def forward(self, x, scale=None, offset=None):
        target = self.production(x)
        if scale is not None:
            target = target * scale
        if offset is not None:
            target = target + offset
        return self.decay() * (target - x)

    def penalty(self) -> torch.Tensor:
        raise NotImplementedError

    def saved_state(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if k not in self.data_buffers}


class LinearRegression(GRNModel):
    """production_i(x) = b_i + sum_j W_ij x_j, with an L1 penalty on W.

    Initially W = 0 and b = wildtype, so the wildtype is a steady state.
    """

    def __init__(self, n_genes: int, l1_w: float):
        super().__init__(n_genes)
        self.l1_w = l1_w
        self.weight = nn.Parameter(torch.zeros(n_genes, n_genes))
        self.bias = nn.Parameter(torch.zeros(n_genes))

    def init_from_data(self, data, generator):
        with torch.no_grad():
            self.bias.copy_(torch.from_numpy(data.wildtype))

    def weights(self) -> torch.Tensor:
        return self.weight * self.input_mask

    def production(self, x):
        return x @ self.weights().T + self.bias

    def penalty(self):
        return self.l1_w * self.weights().abs().sum(dim=1).mean()


_SHARPNESS = 10.0   # softplus beta: close to identity above ~0.3
_MAX_DECAY = 2.0    # only used to express the fixed decay of 1


class KernelSVR(GRNModel):
    """Differentiable support vector regression with per-target input relevances.

    production_i(x) = softplus(b_i + sum_k alpha_ik * exp(-sum_j w_ij (x_j - c_kj)^2))

    The centres c_k (support vectors) are training states. w_ij >= 0 says how much gene j
    matters for gene i, with an L1 penalty on it. The second regulariser is SVR's RKHS norm
    a^T K a, which keeps the function (and its derivatives) smooth.
    """
    data_buffers = ("centers",)

    def __init__(self, n_genes: int, l1_w: float, rkhs: float, width_init: float,
                 n_centers: int = 100):
        super().__init__(n_genes)
        self.l1_w, self.rkhs, self.width_init, self.n_centers = l1_w, rkhs, width_init, n_centers
        self.register_buffer("centers", torch.zeros(n_centers, n_genes))
        # A typical squared distance between states is about 0.04 per gene.
        w0 = width_init / (0.04 * n_genes)
        self.raw_w = nn.Parameter(torch.full((n_genes, n_genes), math.log(math.expm1(w0))))
        self.alpha = nn.Parameter(torch.zeros(n_genes, n_centers))
        self.bias = nn.Parameter(torch.zeros(n_genes))
        start = math.log((1.0 - 0.05) / (_MAX_DECAY - (1.0 - 0.05)))
        self.raw_decay = nn.Parameter(torch.full((n_genes,), start), requires_grad=False)

    def init_from_data(self, data, generator):
        states = torch.from_numpy(data.observed_states())
        order = torch.randperm(len(states), generator=generator)
        picks = order.repeat(self.n_centers // len(states) + 1)[: self.n_centers]
        wildtype = torch.from_numpy(data.wildtype).clamp(0.02, 1.5)
        with torch.no_grad():
            self.centers.copy_(states[picks])
            self.alpha.copy_(0.01 * torch.randn(self.alpha.shape, generator=generator))
            self.bias.copy_(torch.log(torch.expm1(_SHARPNESS * wildtype)) / _SHARPNESS)

    def weights(self) -> torch.Tensor:
        return F.softplus(self.raw_w) * self.input_mask

    def kernel(self, x: torch.Tensor) -> torch.Tensor:
        """Kernel values, shape (batch, targets, centres)."""
        w, c = self.weights(), self.centers
        n, k = self.n_genes, self.n_centers
        # (x - c)^2 weighted per target, expanded into three matrix products
        x2 = (x * x) @ w.T                                                  # (B, n)
        cross_weights = (w.T[:, :, None] * c.T[:, None, :]).reshape(n, n * k)
        cross = (x @ cross_weights).reshape(x.shape[0], n, k)               # (B, n, K)
        c2 = w @ (c * c).T                                                  # (n, K)
        distance = x2[:, :, None] - 2.0 * cross + c2
        return torch.exp(-distance.clamp_min(0.0))

    def production(self, x):
        raw = self.bias + (self.kernel(x) * self.alpha).sum(dim=2)
        return F.softplus(raw, beta=_SHARPNESS)

    def decay(self):
        return 0.05 + _MAX_DECAY * torch.sigmoid(self.raw_decay)

    def penalty(self):
        gram = self.kernel(self.centers)                                    # (K, n, K)
        norm = torch.einsum("ik,kil,il->i", self.alpha, gram, self.alpha).mean()
        relevance = self.weights().sum(dim=1).mean() * 0.04 / self.width_init   # 1 at start
        return self.l1_w * relevance + self.rkhs * norm
