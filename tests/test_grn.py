"""python -m pytest -q    (needs the data, see README.md)"""
import numpy as np
import pytest
import torch

from grn import metrics as ev
from grn import scoring
from grn.data import load_dream4
from grn.ode import integrate, settle
from grn.train import TrainConfig, build_model, train


def test_data_shapes_and_orientation():
    data = load_dream4("size10_1")
    assert data.timeseries.shape == (5, 21, 10)
    assert data.knockouts.shape == data.knockdowns.shape == data.gold.shape == (10, 10)
    assert np.diag(data.gold).sum() == 0
    assert data.gold[0, 1] == 1 and data.gold[1, 0] == 0          # the file says G1 -> G2 only


def test_rk4_matches_exponential_decay():
    x = integrate(lambda x: -x, torch.ones(1, 3), n_intervals=2, dt=1.0, substeps=4)
    assert torch.allclose(x[-1], torch.full((1, 3), float(np.exp(-2.0))), atol=1e-4)


def test_settle_marks_oscillator_unsettled():
    rotate = lambda x: torch.stack([x[:, 1], -x[:, 0]], dim=1)
    assert not settle(rotate, torch.tensor([[1.0, 0.0]]), max_steps=50)[1].any()


def test_perfect_and_reversed_ranking():
    assert ev.auroc(np.array([1.0, 1, 0, 0])) == 1.0 and ev.aupr(np.array([1.0, 1, 0, 0])) == 1.0
    assert ev.auroc(np.array([0.0, 0, 1, 1])) == 0.0


def test_downweighting_lowers_only_the_indirect_edge():
    chain = np.zeros((3, 3))
    chain[0, 1], chain[1, 2], chain[0, 2] = 1.0, 1.0, 0.8         # a -> b -> c and a -> c
    result = scoring.downweight_indirect(chain)
    assert np.allclose([result[0, 1], result[1, 2], result[0, 2]], [1.0, 1.0, 0.0])


@pytest.mark.parametrize("model", ["linear", "kernel_svr"])
def test_training_is_deterministic_and_has_no_self_regulation(model):
    data = load_dream4("size10_1")
    cfg = TrainConfig(model=model, regimes="all_pairs", l1_w=0.005, rkhs=0.01, width_init=1.0,
                      epochs={"A": 4, "B": 2, "C": 2})
    first, second = train(data, cfg), train(data, cfg)
    a, b = scoring.mean_abs_jacobian(first, data), scoring.mean_abs_jacobian(second, data)
    assert np.array_equal(a, b)
    # the diagonal is only the decay term -x_i (kernel_svr) or zero (linear: the weights)
    assert np.allclose(np.diag(a), 1.0 if model == "kernel_svr" else 0.0)


def test_saved_model_holds_no_data():
    data = load_dream4("size10_1")
    cfg = TrainConfig(model="kernel_svr", regimes="BC", l1_w=0.005, rkhs=0.01, width_init=1.0)
    assert "centers" not in build_model(cfg, data)[0].saved_state()
