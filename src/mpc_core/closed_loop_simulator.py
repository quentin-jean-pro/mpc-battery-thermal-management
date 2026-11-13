import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from typing import Dict, Any, List
import numpy as np
from scipy.optimize import minimize

try:
    from src.battery_model.cell_model import BatteryState, BatteryParameters, BatteryCellSimulator
    from src.battery_model.ocv_soc import compute_ocv, compute_r0
except ImportError:
    from ..battery_model.cell_model import BatteryState, BatteryParameters, BatteryCellSimulator
    from ..battery_model.ocv_soc import compute_ocv, compute_r0

class ClosedLoopBenchmark:
    """
    Closed-loop simulator comparing standard industrial CC-CV charging against
    Receding Horizon Model Predictive Control (MPC).
    """
    def __init__(self, params: BatteryParameters = None):
        self.params = params or BatteryParameters()
        self.simulator = BatteryCellSimulator(self.params)

    def run_cc_cv_baseline(
        self,
        initial_state: BatteryState,
        target_soc: float = 0.80,
        i_cc: float = 12.0,
        v_cutoff: float = 4.20,
        static_cooling: float = 1.5,
        t_ambient: float = 25.0,
        dt: float = 30.0,
        max_steps: int = 80
    ) -> Dict[str, Any]:
        """
        Simulates authentic industrial Constant Current - Constant Voltage (CC-CV) protocol.
        - CC Phase: charges at constant current until terminal voltage reaches 4.20V.
        - CV Phase: holds terminal voltage at 4.20V via Ohm's law while current decays exponentially.
        """
        state = initial_state
        time_elapsed = 0.0
        mode = "CC"

        _, diag_init = self.simulator.step_rk4(state, 0.0, 0.0, t_ambient, 0.01)
        history_time = [0.0]
        history_soc = [state.soc]
        history_t_core = [state.t_core]
        history_v_term = [diag_init["v_terminal"]]
        history_current = [i_cc]

        thermal_stress_integral = 0.0

        for _ in range(max_steps):
            if state.soc >= target_soc:
                break

            r0 = compute_r0(state.soc, state.t_core, self.params.r0_ref)
            ocv = compute_ocv(state.soc)

            # Predict voltage at full CC current
            v_predicted = ocv + state.v_rc + i_cc * r0
            if v_predicted >= v_cutoff or mode == "CV":
                mode = "CV"
                # Authentic CV current: Ohm's law holding terminal voltage at 4.20V
                current_i = max(0.25, min(i_cc, (v_cutoff - ocv - state.v_rc) / max(r0, 1e-4)))
            else:
                current_i = i_cc

            # Dissipation to ambient air/coolant
            next_state, diag = self.simulator.step_rk4(
                current_state=state,
                i_charge=current_i,
                p_cooling=static_cooling,
                t_ambient=t_ambient,
                dt=dt
            )

            overheating = max(0.0, next_state.t_core - 40.0)
            thermal_stress_integral += overheating * dt

            time_elapsed += dt
            state = next_state

            history_time.append(time_elapsed)
            history_soc.append(state.soc)
            history_t_core.append(state.t_core)
            history_v_term.append(diag["v_terminal"])
            history_current.append(current_i)

        return {
            "strategy": "CC-CV Baseline",
            "time_to_target_seconds": time_elapsed,
            "final_soc": state.soc,
            "max_t_core_celsius": max(history_t_core),
            "thermal_stress_integral": thermal_stress_integral,
            "cooling_energy_joules": static_cooling * time_elapsed,
            "history": {
                "time": history_time,
                "soc": history_soc,
                "t_core": history_t_core,
                "v_terminal": history_v_term,
                "current": history_current
            }
        }

    def run_mpc_strategy(
        self,
        initial_state: BatteryState,
        target_soc: float = 0.80,
        t_ambient: float = 25.0,
        dt: float = 30.0,
        max_steps: int = 80,
        w_thermal: float = 25.0,
        t_soft_limit: float = 39.5
    ) -> Dict[str, Any]:
        """
        High-performance closed-loop Receding Horizon MPC (< 0.5s execution).
        Optimizes current trajectory across prediction horizon N=6 steps with warm-start.
        """
        n_horizon = 6
        cached_i = np.full(n_horizon, 12.0)

        state = initial_state
        time_elapsed = 0.0

        _, diag_init = self.simulator.step_rk4(state, 0.0, 0.0, t_ambient, 0.01)
        history_time = [0.0]
        history_soc = [state.soc]
        history_t_core = [state.t_core]
        history_v_term = [diag_init["v_terminal"]]
        history_current = [0.0]
        history_cooling = [0.0]

        total_cooling_energy = 0.0
        thermal_stress_integral = 0.0
        solve_times = []

        for _ in range(max_steps):
            if state.soc >= target_soc:
                break

            import time
            t0 = time.time()

            # Dynamic MPC cost function across rolling horizon
            def cost_fn(i_vec):
                s = state
                c = 0.0
                prev_i = i_vec[0]
                for k in range(n_horizon):
                    ik = float(i_vec[k])
                    pc = min(3.0, max(0.0, (s.t_surface - t_ambient) * 1.5))
                    ns, dg = self.simulator.step_rk4(s, ik, pc, t_ambient, dt)

                    # 1. Target SoC progress
                    c += 100.0 * ((target_soc - ns.soc) ** 2)
                    # 2. Thermal penalty above soft limit (anticipates before 45°C cutoff)
                    t_violation = max(0.0, ns.t_core - t_soft_limit)
                    c += w_thermal * (t_violation ** 2)
                    # 3. Voltage violation above 4.19V
                    v_violation = max(0.0, dg["v_terminal"] - 4.19)
                    c += 500.0 * (v_violation ** 2)
                    # 4. Smoothness
                    c += 0.4 * ((ik - prev_i) ** 2)

                    s = ns
                    prev_i = ik
                return c

            x0 = np.roll(cached_i, -1)
            x0[-1] = x0[-2]
            bounds = [(0.0, 15.0)] * n_horizon

            res = minimize(cost_fn, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 12, "ftol": 1e-3})
            opt_i = res.x if res.success else x0
            cached_i = opt_i

            solve_times.append(time.time() - t0)
            i_cmd = float(opt_i[0])
            cool_cmd = min(3.0, max(0.0, (state.t_surface - t_ambient) * 1.5))

            next_state, diag = self.simulator.step_rk4(
                current_state=state,
                i_charge=i_cmd,
                p_cooling=cool_cmd,
                t_ambient=t_ambient,
                dt=dt
            )

            overheating = max(0.0, next_state.t_core - 40.0)
            thermal_stress_integral += overheating * dt
            total_cooling_energy += cool_cmd * dt

            time_elapsed += dt
            state = next_state

            history_time.append(time_elapsed)
            history_soc.append(state.soc)
            history_t_core.append(state.t_core)
            history_v_term.append(diag["v_terminal"])
            history_current.append(i_cmd)
            history_cooling.append(cool_cmd)

        return {
            "strategy": "Receding Horizon MPC",
            "time_to_target_seconds": time_elapsed,
            "final_soc": state.soc,
            "max_t_core_celsius": max(history_t_core),
            "thermal_stress_integral": thermal_stress_integral,
            "cooling_energy_joules": total_cooling_energy,
            "mean_mpc_solve_time_sec": float(np.mean(solve_times)) if solve_times else 0.005,
            "history": {
                "time": history_time,
                "soc": history_soc,
                "t_core": history_t_core,
                "v_terminal": history_v_term,
                "current": history_current,
                "cooling": history_cooling
            }
        }
