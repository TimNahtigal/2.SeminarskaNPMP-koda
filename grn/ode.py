"""Fixed-step RK4 integration and steady-state search."""
from __future__ import annotations

import torch


def rk4_step(f, x, h, k1=None):
    k1 = f(x) if k1 is None else k1
    k2 = f(x + 0.5 * h * k1)
    k3 = f(x + 0.5 * h * k2)
    k4 = f(x + h * k3)
    return x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(f, x0, n_intervals: int, dt: float, substeps: int) -> torch.Tensor:
    """States at the sample times, shape (n_intervals + 1, batch, genes)."""
    h = dt / substeps
    states = [x0]
    x = x0
    for _ in range(n_intervals):
        for _ in range(substeps):
            x = rk4_step(f, x, h)
        states.append(x)
    return torch.stack(states)


@torch.no_grad()
def settle(f, x0, h: float = 1.0, max_steps: int = 200, tol: float = 1e-3):
    """Integrate until max |dx/dt| < tol. Returns (state, mask of the rows that settled)."""
    x = x0.clone()
    slope = f(x)                       # reused as the first RK4 slope
    settled = slope.abs().amax(dim=1) < tol
    for _ in range(max_steps):
        if settled.all():
            break
        x = rk4_step(f, x, h, slope)
        slope = f(x)
        settled = slope.abs().amax(dim=1) < tol
    return x, settled
