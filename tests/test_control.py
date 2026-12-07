import numpy as np
import pytest
import torch

from battmpc.control.mpc import MPC, MPCConfig
from battmpc.control.reduced_model import ReducedModel
from battmpc.control.safety import SafetyConfig, SafetyFilter
from battmpc.model.cell import TC, CellModel, CellParams
from battmpc.model.ocv import OCVTable


@pytest.fixture
def setup():
    soc = np.linspace(0, 1, 11)
    ocv = OCVTable(soc, 3.3 + 0.85 * soc)
    p = CellParams(
        capacity_ah=4.8,
        r0_ref=0.03,
        r0_ea_k=3000,
        r1=0.017,
        tau1=58,
        c_core=80,
        c_surf=4,
        r_cs=1.4,
        r_sa=4.4,
        g_cool=0.25,
        t_coolant_c=30.0,
        dudt_mv_k=[-0.4, -0.15, 0.0, 0.03, -0.06, -0.04],
    )
    return p, ocv


def test_adjoint_gradient_matches_finite_differences(setup):
    p, ocv = setup
    cfg = MPCConfig(horizon=12, t_soft=38.0, t_max=40.0)  # make every barrier active
    rm = ReducedModel(p, ocv, cfg.dt)
    rng = np.random.default_rng(0)
    i, u = rng.uniform(2, 7, 12), rng.uniform(0.1, 0.9, 12)
    x0 = np.array([0.3, 0.01, 41.0])
    ta = np.full(12, 38.0)
    _, g, _, _ = rm.cost_and_grad(x0, i, u, ta, cfg.weights())
    eps = 1e-6
    for j in range(24):
        v = np.concatenate([i, u])
        vp, vm = v.copy(), v.copy()
        vp[j] += eps
        vm[j] -= eps
        fp = rm.cost_and_grad(x0, vp[:12], vp[12:], ta, cfg.weights(), need_grad=False)[0]
        fm = rm.cost_and_grad(x0, vm[:12], vm[12:], ta, cfg.weights(), need_grad=False)[0]
        assert g[j] == pytest.approx((fp - fm) / (2 * eps), rel=1e-4, abs=1e-4), j


def test_reduced_model_tracks_full_model(setup):
    """Singular-perturbation reduction: core temperature within 0.15 °C over 40 min at 1.5C."""
    p, ocv = setup
    full = CellModel(p, ocv)
    rm = ReducedModel(p, ocv, 60.0)
    x = torch.tensor([0.1, 0.0, 39.0, 38.6], dtype=torch.float64)
    z, v1, tc = 0.1, 0.0, 39.0
    for k in range(40):
        ik, uk = 7.5, 0.5 + 0.5 * np.sin(k / 5)
        for _ in range(6):  # plant at 10 s
            x = full.step(x, torch.tensor(ik), torch.tensor(uk), torch.tensor(38.0), 10.0)
        r0, _ = rm.r0(tc)
        e, _ = rm.ent(z)
        q = ik * ik * r0 + ik * v1 + ik * (tc + 273.15) * e
        G = 1 / p.r_sa + p.g_cool * uk
        R = p.r_cs + 1 / G
        tinf = (38.0 / p.r_sa + p.g_cool * uk * p.t_coolant_c) / G
        lam = np.exp(-60.0 / (p.c_core * R))
        tc = lam * tc + (1 - lam) * (tinf + q * R)
        z += rm.beta * ik
        v1 = rm.a * v1 + p.r1 * (1 - rm.a) * ik
    assert tc == pytest.approx(float(x[TC]), abs=0.15)


def test_mpc_respects_limits_and_charges(setup):
    p, ocv = setup
    mpc = MPC(p, ocv, MPCConfig())
    sol = mpc.solve(np.array([0.1, 0.0, 40.0, 39.0]), np.full(40, 38.0))
    assert sol.i[0] > 1.0  # it does charge
    assert sol.predicted_t_core_max < 45.05  # barrier keeps the prediction admissible
    assert sol.predicted_v_max < 4.21
    assert sol.solve_ms < 2000


def test_safety_filter_cuts_current_near_limit(setup):
    p, ocv = setup
    sf = SafetyFilter(CellModel(p, ocv), 60.0, SafetyConfig(i_max=7.5))
    # near-ambient-limited heat rejection: 60 s at 1.5C without cooling would cross 44.5 °C
    hot = np.array([0.5, 0.02, 44.3, 44.0])
    dec = sf.filter(hot, 7.5, 0.0, 43.5)
    assert dec.intervened and dec.i < 7.5 and dec.u == 1.0
    at_limit = np.array([0.5, 0.02, 44.8, 43.0])
    assert sf.filter(at_limit, 7.5, 0.0, 43.5).i == 0.0
    cool = np.array([0.5, 0.0, 30.0, 30.0])
    assert not sf.filter(cool, 3.0, 0.2, 25.0).intervened
