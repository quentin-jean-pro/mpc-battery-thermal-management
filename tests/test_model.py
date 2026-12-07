import numpy as np
import pytest
import torch

from battmpc.model.cell import TC, TS, CellModel, CellParams, thermal_step
from battmpc.model.ocv import OCVTable

T = lambda v: torch.as_tensor(v, dtype=torch.float64)  # noqa: E731


@pytest.fixture
def ocv():
    soc = np.linspace(0, 1, 11)
    return OCVTable(soc, 3.0 + 1.2 * soc - 0.2 * (soc - 0.5) ** 2)


@pytest.fixture
def params():
    return CellParams()


def test_thermal_steady_state_matches_resistor_network(params):
    p = params.tensors()
    q, ta = T(1.5), T(30.0)
    tc, ts = T(30.0), T(30.0)
    for _ in range(200):  # 200 x 600 s, far beyond the slowest time constant
        tc, ts = thermal_step(p, tc, ts, q, T(0.0), ta, 600.0)
    assert tc.item() == pytest.approx(30.0 + 1.5 * (params.r_cs + params.r_sa), abs=1e-6)
    assert ts.item() == pytest.approx(30.0 + 1.5 * params.r_sa, abs=1e-6)


def test_zoh_discretisation_is_exact_under_constant_input(params):
    """One 300 s step must equal 300 steps of 1 s (exact ZOH), unlike explicit schemes."""
    p = params.tensors()
    args = (T(2.0), T(0.7), T(35.0))
    big = thermal_step(p, T(40.0), T(36.0), *args, 300.0)
    tc, ts = T(40.0), T(36.0)
    for _ in range(300):
        tc, ts = thermal_step(p, tc, ts, *args, 1.0)
    assert big[0].item() == pytest.approx(tc.item(), abs=1e-9)
    assert big[1].item() == pytest.approx(ts.item(), abs=1e-9)


def test_cooling_lowers_casing_temperature(params):
    p = params.tensors()
    hot = thermal_step(p, T(45.0), T(42.0), T(3.0), T(0.0), T(35.0), 120.0)
    cooled = thermal_step(p, T(45.0), T(42.0), T(3.0), T(1.0), T(35.0), 120.0)
    assert cooled[1] < hot[1] and cooled[0] < hot[0]


def test_coulomb_counting(params, ocv):
    m = CellModel(params, ocv)
    x0 = T([0.2, 0.0, 25.0, 25.0])
    i = torch.full((360,), params.capacity_ah * 0.5)  # C/2 for 1 h -> +50 % SOC
    xs, _ = m.simulate(x0, i, T(0.0), T(25.0), 10.0)
    assert xs[-1, 0].item() == pytest.approx(0.7, abs=1e-9)


def test_charging_heats_core_above_casing(params, ocv):
    m = CellModel(params, ocv)
    x0 = T([0.2, 0.0, 25.0, 25.0])
    xs, v = m.simulate(x0, torch.full((60,), 5.0), T(0.0), T(25.0), 10.0)
    assert (xs[1:, TC] > xs[1:, TS]).all()
    assert (xs[1:, TS] > 25.0).all()
    assert (v[1:] > ocv(xs[1:-1, 0])).all()  # charging overpotential is positive


def test_ocv_monotone_and_invertible(ocv):
    z = np.linspace(0.05, 0.95, 19)
    v = ocv(T(z)).numpy()
    assert np.all(np.diff(v) > 0)
    np.testing.assert_allclose(ocv.inverse(v), z, atol=1e-9)


def test_jacobians_match_finite_differences(params, ocv):
    m = CellModel(params, ocv)
    x = T([0.5, 0.01, 35.0, 32.0])
    f_jac, h_jac, _ = m.jacobians(x, 4.0, 0.3, 30.0, 10.0)
    eps = 1e-6
    for j in range(4):
        dx = torch.zeros(4, dtype=torch.float64)
        dx[j] = eps
        fd = (
            m.step(x + dx, T(4.0), T(0.3), T(30.0), 10.0)
            - m.step(x - dx, T(4.0), T(0.3), T(30.0), 10.0)
        ) / (2 * eps)
        np.testing.assert_allclose(f_jac[:, j].numpy(), fd.numpy(), rtol=1e-5, atol=1e-8)


def test_ocv_end_segments_keep_a_slope():
    """A non-increasing end point (noise at cut-off) must not leave a flat segment, where SOC
    would be unobservable for the EKF -- regression: an estimator started at 0 % never moved."""
    soc = np.linspace(0, 1, 11)
    v = 3.0 + 1.2 * soc
    v[0] = v[1] + 0.01  # noisy point at cut-off
    v[-1] = v[-2] - 0.01
    t = OCVTable(soc, v)
    z = torch.tensor([-0.02, 0.0, 0.05, 0.95, 1.0, 1.02], dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(t(z).sum(), z)
    assert torch.all(g > 1.0)
