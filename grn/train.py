"""Training of one model on one network. Every input is in TrainConfig."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .models import GRNModel, KernelSVR, LinearRegression
from .regimes import build_regime

MODELS = {"linear": LinearRegression, "kernel_svr": KernelSVR}
# regime combination -> (regimes, how regime A is rolled out)
REGIME_SETS = {"all_pairs": ("ABC", "all_pairs"), "one_step": ("ABC", "one_step"), "BC": ("BC", "one_step")}
SUBSTEPS = {"linear": 4, "kernel_svr": 1}     # RK4 steps per sample interval
LOG_EVERY = 25


@dataclass
class TrainConfig:
    model: str                              # "linear" or "kernel_svr"
    regimes: str                            # "all_pairs", "one_step" (both A+B+C) or "BC"
    l1_w: float                             # L1 penalty on the weights
    rkhs: float | None = None               # kernel_svr: smoothness penalty
    width_init: float | None = None         # kernel_svr: initial kernel width
    lr: float = 0.02                        # Adam learning rate
    epsilon: float = 0.01                   # smaller errors cost nothing
    epochs: dict = field(default_factory=lambda: {"A": 200, "B": 100, "C": 100})
    sample_dt: float = 1.0                  # model time between samples (DREAM4 1.0, DREAM3 0.2)
    substeps: int = 1
    seed: int = 0
    grad_clip: float = 5.0
    perturbation_end: int = 10              # time index where the perturbation is removed
    batch_starts: int = 64                  # regime A: random start points per step
    l1_offset: float = 0.01                 # L1 penalty on the learned perturbation
    settle_max_steps: int = 100             # regimes B and C
    settle_tol: float = 5e-3
    grad_steps: int = 5

    @property
    def a_method(self) -> str:
        return REGIME_SETS[self.regimes][1]


def build_model(cfg: TrainConfig, data) -> tuple[GRNModel, torch.Generator]:
    """A freshly initialised model and the random generator used during training."""
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    params = {"l1_w": cfg.l1_w}
    if cfg.model == "kernel_svr":
        params.update(rkhs=cfg.rkhs, width_init=cfg.width_init)
    model = MODELS[cfg.model](data.n_genes, **params)
    model.init_from_data(data, generator)
    return model, generator


def train(data, cfg: TrainConfig, log=None) -> GRNModel:
    """The regimes take turns, one optimiser step each. A regime with fewer epochs than the
    longest one is spread evenly over the training. Raises RuntimeError if the loss diverges."""
    model, generator = build_model(cfg, data)
    names = list(REGIME_SETS[cfg.regimes][0])
    regimes = {k: build_regime(k, data, cfg) for k in names}
    parameters = list(model.parameters())
    for k in names:
        parameters += list(regimes[k].parameters())
    optimizer = torch.optim.Adam(parameters, lr=cfg.lr)
    total = max(cfg.epochs[k] for k in names)
    for epoch in range(total):
        report = []
        for name in names:
            count = cfg.epochs[name]
            if (epoch + 1) * count // total == epoch * count // total:
                continue
            optimizer.zero_grad()
            fit_loss, fit = regimes[name].loss(model, generator)
            loss = fit_loss + model.penalty()
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} in regime {name}, epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
            optimizer.step()
            report.append(f"{name} {fit.item():.4f}")
        if log and (epoch % LOG_EVERY == 0 or epoch == total - 1):
            log(f"epoch {epoch}: " + ", ".join(report))
    model.eval()
    return model
