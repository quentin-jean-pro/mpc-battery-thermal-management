import numpy as np
import pytest

from battmpc.identification.thermal import ThermalWindow, fit_thermal, simulate_thermal

TRUE = {"c_core": 55.0, "c_surf": 18.0, "r_cs": 1.8, "r_sa": 9.0}
T_AMB, DT = 25.0, 10.0


def _windows(rng, n_win=4, n=360, noise=0.03):
    wins = []
    for w in range(n_win):
        q = np.zeros(n)
        q[40 + 10 * w : 200 + 10 * w] = 1.2 + 0.3 * w  # discharge-like heat pulse
        q[250:330] = 0.15  # slow charge
        tc, ts = simulate_thermal(TRUE, T_AMB, q, 25.0 + w, 25.0 + w, DT)
        wins.append(
            ThermalWindow(
                q, ts + rng.normal(0, noise, ts.shape), tc + rng.normal(0, noise, tc.shape)
            )
        )
    return wins


def test_recovers_parameters_with_core_measurement():
    fit = fit_thermal(_windows(np.random.default_rng(0)), DT, observe_core=True, max_iter=300)
    for k, v in TRUE.items():
        assert fit.params[k] == pytest.approx(v, rel=0.05), k
    assert fit.t_amb == pytest.approx(T_AMB, abs=0.05)
    assert fit.rmse_core < 0.05


def test_surface_only_is_less_identifiable():
    wins = _windows(np.random.default_rng(1))
    lab = fit_thermal(wins, DT, observe_core=True, max_iter=300)
    field = fit_thermal(wins, DT, observe_core=False, max_iter=300)
    # losing the core sensor inflates the uncertainty on the core-side parameters
    assert field.rel_std["c_core"] > 2 * lab.rel_std["c_core"]
    assert field.cond > lab.cond
