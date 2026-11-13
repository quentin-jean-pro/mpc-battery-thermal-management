import json
from typing import Dict, Any, Tuple
import numpy as np
from scipy.optimize import minimize
import os
import sys
from pathlib import Path

# Add project root and src to sys.path
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.battery_model.cell_model import BatteryState, BatteryParameters, BatteryCellSimulator

class BatteryParameterIdentifier:
    """
    System Identification & Bayesian MAP Parameter Estimation for Lithium-Ion 2-RC Cells.
    Calibrates equivalent circuit resistances, capacitances, and thermal conduction parameters.
    """
    def __init__(self, nominal_capacity_ah: float = 5.0):
        self.capacity_ah = nominal_capacity_ah

    def generate_synthetic_hppc_profile(
        self,
        duration_seconds: float = 600.0,
        dt: float = 1.0,
        noise_std_v: float = 0.002,
        noise_std_t: float = 0.05
    ) -> Dict[str, np.ndarray]:
        """
        Generates standard Hybrid Pulse Power Characterization (HPPC) discharge/charge pulse telemetry.
        """
        time_steps = int(duration_seconds / dt)
        current_profile = np.zeros(time_steps)

        # Pulse sequences: rest, 10A discharge, rest, 8A charge, rest
        current_profile[30:90] = -10.0   # 10A discharge pulse
        current_profile[180:240] = 8.0   # 8A charge pulse
        current_profile[360:420] = -12.0 # 12A discharge pulse
        current_profile[480:540] = 10.0  # 10A charge pulse

        sim = BatteryCellSimulator(BatteryParameters(nominal_capacity_ah=self.capacity_ah))
        state = BatteryState(soc=0.50, v_rc=0.0, t_core=25.0, t_surface=25.0)

        true_v = []
        true_tc = []

        for k in range(time_steps):
            i_k = current_profile[k]
            state, diag = sim.step_rk4(
                current_state=state,
                i_charge=max(0.0, i_k) if i_k > 0 else i_k,
                p_cooling=10.0,
                t_ambient=25.0,
                dt=dt
            )
            true_v.append(diag["v_terminal"])
            true_tc.append(state.t_core)

        # Add Gaussian measurement noise
        noisy_v = np.array(true_v) + np.random.normal(0, noise_std_v, time_steps)
        noisy_t = np.array(true_tc) + np.random.normal(0, noise_std_t, time_steps)

        return {
            "time": np.arange(time_steps) * dt,
            "current": current_profile,
            "measured_voltage": noisy_v,
            "measured_temp": noisy_t,
            "dt": dt
        }

    def fit_parameters_map(
        self,
        hppc_data: Dict[str, np.ndarray],
        prior_params: BatteryParameters = None
    ) -> Dict[str, Any]:
        """
        Calibrates [R0, R1, C1, R_cs, R_sc] via Bayesian Maximum A Posteriori (MAP) estimation.
        """
        prior = prior_params or BatteryParameters()
        # Initial parameter vector theta: [r0, r1, c1, r_cs, r_sc]
        theta0 = np.array([prior.r0_ref, prior.r1, prior.c1, prior.r_core_surface, prior.r_surface_coolant])

        measured_v = hppc_data["measured_voltage"]
        currents = hppc_data["current"]
        dt = hppc_data["dt"]
        num_points = len(measured_v)

        # Prior covariance / variance
        prior_variances = np.array([1e-5, 1e-5, 1e4, 0.2, 0.2])

        def loss(theta):
            r0_est, r1_est, c1_est, r_cs_est, r_sc_est = theta

            p_test = BatteryParameters(
                nominal_capacity_ah=self.capacity_ah,
                r0_ref=float(r0_est),
                r1=float(r1_est),
                c1=float(c1_est),
                r_core_surface=float(r_cs_est),
                r_surface_coolant=float(r_sc_est)
            )
            sim = BatteryCellSimulator(p_test)
            st = BatteryState(soc=0.50, v_rc=0.0, t_core=25.0, t_surface=25.0)

            sim_v = []
            for k in range(num_points):
                i_k = currents[k]
                st, diag = sim.step_rk4(st, i_charge=max(0.0, i_k) if i_k > 0 else i_k, p_cooling=10.0, t_ambient=25.0, dt=dt)
                sim_v.append(diag["v_terminal"])

            # Residual Sum of Squares (Voltage)
            rss_v = np.sum((measured_v - np.array(sim_v)) ** 2)

            # Bayesian MAP Regularization (prior penalty)
            prior_penalty = np.sum(((theta - theta0) ** 2) / prior_variances)

            return rss_v + 0.05 * prior_penalty

        bounds = [
            (0.005, 0.080),  # R0
            (0.002, 0.050),  # R1
            (500.0, 5000.0), # C1
            (0.5, 5.0),      # R_cs
            (0.5, 5.0)       # R_sc
        ]

        res = minimize(loss, x0=theta0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40})
        opt_theta = res.x

        rmse_v = float(np.sqrt(res.fun / num_points))

        calibrated = {
            "r0_ref_ohms": float(opt_theta[0]),
            "r1_ohms": float(opt_theta[1]),
            "c1_farads": float(opt_theta[2]),
            "r_core_surface_k_w": float(opt_theta[3]),
            "r_surface_coolant_k_w": float(opt_theta[4]),
            "voltage_rmse_volts": round(rmse_v, 5),
            "convergence_success": res.success
        }

        return calibrated

def run_identification():
    identifier = BatteryParameterIdentifier(nominal_capacity_ah=5.0)
    print("🔋 Generating synthetic HPPC test profile...")
    data = identifier.generate_synthetic_hppc_profile()
    
    print("🔬 Running Bayesian MAP parameter estimation...")
    results = identifier.fit_parameters_map(data)

    out_path = Path(__file__).resolve().parent.parent.parent / "models" / "best_cell_parameters_nmc21700.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"✅ Calibrated parameters saved to '{out_path}':")
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_identification()
